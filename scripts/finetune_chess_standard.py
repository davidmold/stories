"""
Fine-tune Llama 3.2 3B on STANDARD chess positions using QLoRA.

This trains the model to play standard chess (not Chess960) by learning from
real games. Key differences from Chess960 training:
- All games start from the same position (standard chess setup)
- Includes opening moves (skip-opening 0) to learn good opening principles
- More games available (810k+ vs 442k Chess960)

Expected outcome: Better ELO than Chess960 model due to:
1. Concentrated learning on one starting position
2. Opening theory training (e4/d4 are good first moves!)
3. Larger dataset

Usage:
    python scripts/finetune_chess_standard.py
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

    MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
    OUTPUT_DIR = "out-chess-standard-llama3"  # DIFFERENT from Chess960 model!

    # Data paths - Use pre-tokenized data if available (faster!)
    USE_PRETOKENIZED = False  # Set to False to use raw JSONL (temporarily disabled due to data format issue)

    if USE_PRETOKENIZED:
        TRAIN_DATA = "data/chess_standard_finetune_processed/train"
        VAL_DATA = "data/chess_standard_finetune_processed/val"
    else:
        TRAIN_DATA = "data/chess_standard_finetune/train.jsonl"
        VAL_DATA = "data/chess_standard_finetune/val.jsonl"

    # Training hyperparameters - OPTIMIZED FOR RTX 5060 Ti 16GB
    # Goal: ~2-3 hours training time, similar quality to Chess960 model
    MAX_STEPS = 3000  # Reduced from 10k (enough for decent results based on Chess960)
    BATCH_SIZE = 6    # Reduced from 8 to avoid OOM (was using 97% VRAM)
    GRADIENT_ACCUM_STEPS = 5  # Increased to maintain ~30 effective batch size
    LEARNING_RATE = 1e-4
    MAX_SEQ_LENGTH = 256

    # LoRA configuration - OPTIMIZED FOR CONSUMER HARDWARE
    # R=8 worked fine for Chess960, using same here for consistency
    LORA_R = 8   # Reduced from 32 (4x faster, still good quality)
    LORA_ALPHA = 16  # Scale with R
    LORA_DROPOUT = 0.05

    # System
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # =========================================================================
    # Check prerequisites
    # =========================================================================

    print("=" * 70)
    print("Standard Chess Fine-Tuning - Setup")
    print("=" * 70)

    # Check HuggingFace authentication
    if not check_hf_login():
        return

    # Check data files exist
    train_path = Path(TRAIN_DATA)
    val_path = Path(VAL_DATA)

    if not train_path.exists():
        print(f"\n✗ Error: Training data not found at {TRAIN_DATA}")
        if USE_PRETOKENIZED:
            print("\nRun pre-tokenization first:")
            print("  python scripts/preprocess_chess_dataset.py \\")
            print("    --input-dir data/chess_standard_finetune \\")
            print("    --output-dir data/chess_standard_finetune_processed")
        else:
            print("\nRun data preparation first:")
            print("  python scripts/prepare_chess_data.py \\")
            print("    --pgn data/chess/lichess_db_standard_rated_2014-04.pgn \\")
            print("    --output-dir data/chess_standard_finetune \\")
            print("    --skip-opening 0 \\")
            print("    --max-games 100000")
        return

    if not val_path.exists():
        print(f"\n✗ Error: Validation data not found at {VAL_DATA}")
        if USE_PRETOKENIZED:
            print("\nRun pre-tokenization first (same command as above)")
        else:
            print("\nRun data preparation first (same command as above)")
        return

    # Count samples (different for pre-tokenized vs raw data)
    if USE_PRETOKENIZED:
        # Pre-tokenized data is in Arrow format, just print placeholder
        print(f"\n✓ Using pre-tokenized data")
        print(f"  Train: {TRAIN_DATA}")
        print(f"  Val: {VAL_DATA}")
    else:
        # Count lines in JSONL files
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
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "right"

    # Load model
    print("Loading model (this may take a few minutes)...")
    device_map = {"": 0} if torch.cuda.is_available() else None

    # Try to detect if flash_attn is available, otherwise use SDPA
    try:
        import flash_attn
        attn_impl = "flash_attention_2"
        print("✓ Flash Attention 2 detected")
    except ImportError:
        attn_impl = "sdpa"
        print("✓ Using SDPA (scaled dot product attention)")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
        dtype=compute_dtype,
        attn_implementation=attn_impl,
    )

    # Warn if any module is on CPU
    if hasattr(model, "hf_device_map") and any(str(d).startswith("cpu") for d in model.hf_device_map.values()):
        print("\n⚠ Warning: Some layers are on CPU. This will be very slow.")
        print("   Consider closing other GPU apps or reducing batch size.")

    print(f"✓ Model loaded")
    print(f"  Total parameters: {model.num_parameters():,}")

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    print("✓ Prepared for k-bit training")

    # =========================================================================
    # Apply LoRA
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Applying LoRA (Low-Rank Adaptation)")
    print("=" * 70)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    # Disable cache during training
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

    if USE_PRETOKENIZED:
        # Load pre-tokenized Arrow datasets
        from datasets import load_from_disk
        dataset = {
            "train": load_from_disk(TRAIN_DATA),
            "validation": load_from_disk(VAL_DATA)
        }
        print(f"✓ Pre-tokenized dataset loaded")
        print(f"  Train: {len(dataset['train']):,} samples")
        print(f"  Validation: {len(dataset['validation']):,} samples")
        print(f"✓ Dataset ready (already tokenized, training will start fast!)")
    else:
        # Load raw JSONL files
        dataset = load_dataset("json", data_files={
            "train": TRAIN_DATA,
            "validation": VAL_DATA
        })
        print(f"✓ Dataset loaded")
        print(f"  Train: {len(dataset['train']):,} samples")
        print(f"  Validation: {len(dataset['validation']):,} samples")
        print(f"✓ Dataset ready (will be tokenized dynamically during training)")

    # =========================================================================
    # Training Configuration
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Training Configuration")
    print("=" * 70)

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
        max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.02,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=True,
        gradient_checkpointing=False,
        dataloader_num_workers=0,  # Reduced from 2 to save memory
        dataloader_pin_memory=True,
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=5,
        logging_first_step=True,
        eval_strategy="no",  # Disabled - eval takes 4+ hours with SFTTrainer
        save_strategy="steps",
        save_steps=500,  # Save every 500 steps
        save_total_limit=3,
        report_to="none",
        seed=42,
        max_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    # =========================================================================
    # Initialize Trainer
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Initializing Trainer")
    print("=" * 70)

    if USE_PRETOKENIZED:
        # Pre-tokenized data: Use regular Trainer with DataCollatorForLanguageModeling
        from transformers import Trainer, DataCollatorForLanguageModeling

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            data_collator=data_collator,
        )
        print("✓ Trainer initialized with pre-tokenized data")
    else:
        # Raw JSONL data: Use SFTTrainer with formatting function
        from transformers import DataCollatorForLanguageModeling

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )

        def formatting_func(example):
            return example["text"]

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            processing_class=tokenizer,
            formatting_func=formatting_func,
            data_collator=data_collator,
        )
        print("✓ SFTTrainer initialized with dynamic padding")

    # =========================================================================
    # Train!
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("Starting Training - STANDARD CHESS MODEL")
    print("=" * 70)
    print(f"\nTraining for {MAX_STEPS:,} steps")
    print(f"Expected time: ~2-3 hours on RTX 5060 Ti 16GB")
    print(f"Expected speed: ~3.5 seconds per step (after first few slow steps)")
    print(f"\nThis model will learn:")
    print(f"  ✓ Opening theory (e4/d4 are good first moves)")
    print(f"  ✓ Standard chess from move 1 onwards")
    print(f"  ✓ All phases: opening, middlegame, endgame")
    print(f"\nExpected improvement over Chess960 model:")
    print(f"  ✓ Better opening play")
    print(f"  ✓ Higher ELO (900-1100 target vs 770)")
    print(f"  ✓ Longer games (survives past move 12!)")
    print()

    # Start training
    metrics = trainer.train()

    try:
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

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"✓ Model saved to: {OUTPUT_DIR}")

    # =========================================================================
    # Training Complete
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("✓ TRAINING COMPLETE - STANDARD CHESS MODEL!")
    print("=" * 70)

    print(f"\nModel saved to: {OUTPUT_DIR}/")
    print(f"\nNext steps:")
    print(f"1. Test the model:")
    print(f"   python scripts/rate_chess_model.py --model {OUTPUT_DIR} --games 5")
    print(f"\n2. Compare with Chess960 model:")
    print(f"   python scripts/rate_chess_model.py --model out-chess960-llama3 --games 5")
    print(f"\n3. Have them play each other (TODO: implement this!)")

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
