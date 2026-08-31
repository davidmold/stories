"""
Fine-tune Llama 3.2 3B on Chess960 positions using QLoRA.

EXTENDED CONFIGURATION for better chess understanding (80%+ legal moves target).

This trains the model to:
1. Play legal chess moves
2. Exhibit human-like mistakes (ELO 1000-1600)
3. Work with Chess960 (no opening book)
4. Respond to skill level conditioning

Hardware requirements:
- A100 40GB: BATCH_SIZE=16 (recommended, ~3-4 hours)
- RTX 5060 Ti 16GB: BATCH_SIZE=8 (~10 hours)
- 16GB minimum, ~32GB RAM, ~20GB disk space

Training configuration:
- 10,000 steps (vs 2,000 in quick config)
- LoRA R=32 (vs R=8 in quick config)
- Lower learning rate (1e-4 vs 2e-4)
- Expected time: ~3-4 hours on A100, ~10 hours on RTX 5060 Ti

Usage:
    python scripts/finetune_chess_llama.py
"""

import os
# Prevent tokenizers parallelism warning after DataLoader forks
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from huggingface_hub import login


def check_hf_login():
    """Check if user is logged in to HuggingFace, prompt if not."""
    try:
        from huggingface_hub import HfFolder
        token = HfFolder.get_token()
        if token:
            print("✓ HuggingFace authentication found")
            return True
    except:
        pass

    print("\n" + "="*70)
    print("HuggingFace Authentication Required")
    print("="*70)
    print("\nLlama models require HuggingFace authentication.")
    print("\nOption 1 (Recommended): Login via CLI (one-time)")
    print("  1. Run: huggingface-cli login")
    print("  2. Enter your token from: https://huggingface.co/settings/tokens")
    print("  3. Re-run this script")
    print("\nOption 2: Enter token now")

    response = input("\nEnter your HuggingFace token (or 'exit' to quit): ").strip()

    if response.lower() == 'exit':
        print("Exiting. Please login with: huggingface-cli login")
        return False

    if response:
        try:
            login(token=response)
            print("✓ Successfully authenticated!")
            return True
        except Exception as e:
            print(f"✗ Authentication failed: {e}")
            return False

    return False


def main():
    # =========================================================================
    # Configuration
    # =========================================================================

    # Model selection
    # Use TinyLlama (no license required) or Llama 3.2 3B (requires Meta license approval)
    # MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # No auth needed, good quality
    MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"  # License approved!
    OUTPUT_DIR = "out-chess960-llama3-extended"

    # Data paths
    TRAIN_DATA = "data/chess/train.jsonl"
    VAL_DATA = "data/chess/val.jsonl"

    # Training hyperparameters - EXTENDED CONFIGURATION FOR BETTER CHESS
    MAX_STEPS = 10000  # 5x more training (was 2000)
    BATCH_SIZE = 16  # Larger for A100, keep at 8 for RTX 5060 Ti
    GRADIENT_ACCUM_STEPS = 2  # Effective batch = 32
    LEARNING_RATE = 1e-4  # Lower for fine-grained learning (was 2e-4)
    MAX_SEQ_LENGTH = 256  # Short - chess prompts are typically < 200 tokens

    # LoRA configuration - IMPROVED FOR CHESS UNDERSTANDING
    LORA_R = 32  # 4x more capacity (was 8)
    LORA_ALPHA = 64  # Scale with R (was 16)
    LORA_DROPOUT = 0.05

    # System
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # =========================================================================
    # Check prerequisites
    # =========================================================================

    print("=" * 70)
    print("Chess960 Fine-Tuning - Setup")
    print("=" * 70)

    # Check HuggingFace authentication
    if not check_hf_login():
        return

    # Check data files exist
    train_path = Path(TRAIN_DATA)
    val_path = Path(VAL_DATA)

    if not train_path.exists():
        print(f"\n✗ Error: Training data not found at {TRAIN_DATA}")
        print("\nRun data preparation first:")
        print("  python scripts/prepare_chess_data.py")
        return

    if not val_path.exists():
        print(f"\n✗ Error: Validation data not found at {VAL_DATA}")
        print("\nRun data preparation first:")
        print("  python scripts/prepare_chess_data.py")
        return

    # Count samples
    with open(train_path) as f:
        train_count = sum(1 for _ in f)
    with open(val_path) as f:
        val_count = sum(1 for _ in f)

    print(f"\n✓ Training data: {train_count:,} samples")
    print(f"✓ Validation data: {val_count:,} samples")

    # Check GPU
    if not torch.cuda.is_available():
        print("\n⚠ Warning: CUDA not available. Training will be VERY slow on CPU.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    else:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"✓ GPU: {gpu_name} ({gpu_memory:.1f} GB)")

    # Enable faster matmul where supported
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    # Choose the best compute dtype available
    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
    use_bf16 = bf16_supported
    print(f"✓ Compute dtype: {'bf16' if use_bf16 else 'fp16'}")

    # =========================================================================
    # Load Model with 4-bit Quantization
    # =========================================================================

    print(f"\n{'=' * 70}")
    print(f"Loading Model: {MODEL_NAME}")
    print("=" * 70)
    print("This will download ~6GB on first run (cached afterwards)")

    # 4-bit quantization config for memory efficiency
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # Normal float 4-bit
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,  # Nested quantization for memory
    )

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "right"  # Required for decoder-only models

    # Load model
    print("Loading model (this may take a few minutes)...")
    device_map = {"": 0} if torch.cuda.is_available() else None

    # Try to detect if flash_attn is available, otherwise use SDPA
    try:
        import flash_attn
        attn_impl = "flash_attention_2"
        print("✓ Flash Attention 2 detected")
    except ImportError:
        attn_impl = "sdpa"  # PyTorch's built-in scaled dot product attention (still fast!)
        print("✓ Using SDPA (scaled dot product attention) - still fast!")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map=device_map,  # Keep model fully on GPU to avoid CPU offload
        trust_remote_code=True,
        dtype=compute_dtype,  # Changed from torch_dtype to dtype
        attn_implementation=attn_impl,
    )

    # Warn if any module is on CPU (can cause 10s+ steps)
    if hasattr(model, "hf_device_map") and any(str(d).startswith("cpu") for d in model.hf_device_map.values()):
        print("\n⚠ Warning: Some layers are on CPU. This will be very slow.")
        print("   Consider closing other GPU apps or reducing batch size/seq length.")

    print(f"✓ Model loaded")
    print(f"  Total parameters: {model.num_parameters():,}")

    # Prepare for k-bit training (disable gradient checkpointing for speed)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    print("✓ Prepared for k-bit training")

    # =========================================================================
    # Apply LoRA
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Applying LoRA (Low-Rank Adaptation)")
    print("=" * 70)

    lora_config = LoraConfig(
        r=LORA_R,  # Rank of low-rank matrices
        lora_alpha=LORA_ALPHA,  # Scaling factor
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
            "gate_proj", "up_proj", "down_proj"  # MLP
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    # Disable cache during training to save memory and speed up
    try:
        model.config.use_cache = False
    except Exception:
        pass

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params

    print(f"✓ LoRA applied")
    print(f"  Trainable params: {trainable_params:,} ({trainable_pct:.2f}%)")
    print(f"  Total params: {total_params:,}")

    # =========================================================================
    # Load Dataset
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Loading Dataset")
    print("=" * 70)

    dataset = load_dataset("json", data_files={
        "train": TRAIN_DATA,
        "validation": VAL_DATA
    })

    print(f"✓ Dataset loaded")
    print(f"  Train: {len(dataset['train']):,} samples")
    print(f"  Validation: {len(dataset['validation']):,} samples")

    # NOTE: We don't pre-tokenize here - SFTTrainer will handle it more efficiently
    # with dynamic batching and packing
    print(f"✓ Dataset ready (will be tokenized dynamically during training)")

    # =========================================================================
    # Training Configuration
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Training Configuration")
    print("=" * 70)

    # Calculate training info
    samples_per_step = BATCH_SIZE * GRADIENT_ACCUM_STEPS
    total_samples_seen = MAX_STEPS * samples_per_step

    print(f"  Max steps: {MAX_STEPS:,}")
    print(f"  Batch size (per device): {BATCH_SIZE}")
    print(f"  Gradient accumulation: {GRADIENT_ACCUM_STEPS}")
    print(f"  Effective batch size: {samples_per_step}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Total samples processed: ~{total_samples_seen:,}")
    print(f"  Max sequence length: {MAX_SEQ_LENGTH}")

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,

        # Training duration
        max_steps=MAX_STEPS,  # Train for fixed number of steps instead of epochs

        # Batch sizes
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,

        # Optimization
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.02,  # 2% warmup
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",  # Memory-efficient optimizer

        # Mixed precision
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=True,

        # Memory optimization
        gradient_checkpointing=False,  # Disabled for speed (model fits in memory anyway)

        # Dataloader performance (reduced workers for SFTTrainer with dynamic tokenization)
        dataloader_num_workers=2,  # Fewer workers - tokenization is fast
        dataloader_pin_memory=True,

        # Logging
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=5,
        logging_first_step=True,

        # Evaluation
        eval_strategy="steps",
        eval_steps=500,  # Evaluate every 500 steps (~30 min)

        # Saving
        save_strategy="steps",
        save_steps=500,  # Save every 500 steps
        save_total_limit=3,  # Keep only 3 checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",

        # Misc
        report_to="none",  # Disable wandb (change to "wandb" if you want tracking)
        seed=42,

        # SFT-specific settings
        max_length=MAX_SEQ_LENGTH,  # Maximum sequence length
        packing=False,  # Disabled - requires flash_attn to avoid cross-contamination
        # Note: We use dynamic padding instead (see data_collator below)
    )

    # =========================================================================
    # Initialize Trainer
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Initializing Trainer")
    print("=" * 70)

    # Use SFTTrainer for efficient instruction fine-tuning
    # Uses dynamic padding to minimize wasted computation (chess moves are short!)

    # Formatting function to extract text from dataset
    def formatting_func(example):
        return example["text"]

    # Dynamic padding collator - pads only to the longest sequence in each batch
    from transformers import DataCollatorForLanguageModeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        formatting_func=formatting_func,
        data_collator=data_collator,  # Dynamic padding for efficiency
    )

    print("✓ SFTTrainer initialized with dynamic padding")
    if hasattr(model, "hf_device_map"):
        # Quick device map summary for debugging
        device_summary = {k: str(v) for k, v in list(model.hf_device_map.items())[:5]}
        print(f"Device map sample: {device_summary} ...")

    # =========================================================================
    # Train!
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Starting Training")
    print("=" * 70)
    print(f"\nTraining for {MAX_STEPS:,} steps")
    print(f"Expected time: ~2 hours ({MAX_STEPS * 3.5 / 3600:.1f}h at 3.5s/step)")
    print(f"Expected speed: 3-5 seconds per step (dynamic padding)")
    print(f"Note: Install flash-attn for 2-3x speedup with packing")
    print(f"Progress will be logged every 5 steps\n")
    print("You can monitor:")
    print(f"  - Training loss (should decrease)")
    print(f"  - Eval loss (should decrease, stay close to train loss)")
    print(f"  - GPU memory (should be ~14-15GB)\n")

    # Start training
    metrics = trainer.train()
    try:
        # Print quick throughput summary if available
        train_metrics = metrics.metrics if hasattr(metrics, 'metrics') else metrics
        if isinstance(train_metrics, dict):
            runtime = train_metrics.get('train_runtime', None)
            sps = train_metrics.get('train_samples_per_second', None)
            if runtime is not None:
                print(f"\nTraining runtime: {runtime:.2f}s")
            if sps is not None:
                print(f"Training throughput: {sps:.2f} samples/s")
    except Exception:
        pass

    # =========================================================================
    # Save Model
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Saving Model")
    print("=" * 70)

    # Save LoRA weights
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"✓ Model saved to: {OUTPUT_DIR}")

    # =========================================================================
    # Training Complete
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)

    print(f"\nModel saved to: {OUTPUT_DIR}/")
    print(f"\nFiles created:")
    print(f"  - adapter_config.json (LoRA configuration)")
    print(f"  - adapter_model.safetensors (trained weights)")
    print(f"  - tokenizer files")

    print(f"\nNext steps:")
    print(f"1. Create inference script (see docs/chess-implementation-plan.md Phase 3)")
    print(f"2. Test the model:")
    print(f"   python scripts/play_chess.py")
    print(f"\n3. Evaluate against Stockfish:")
    print(f"   python scripts/evaluate_chess.py")

    # Show final eval loss
    if trainer.state.log_history:
        final_metrics = [m for m in trainer.state.log_history if "eval_loss" in m]
        if final_metrics:
            final_eval_loss = final_metrics[-1]["eval_loss"]
            print(f"\nFinal validation loss: {final_eval_loss:.4f}")
            if final_eval_loss < 1.0:
                print("✓ Excellent! Model should play well.")
            elif final_eval_loss < 2.0:
                print("✓ Good! Model should play decently.")
            else:
                print("⚠ Loss is high - may need more training or data.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
