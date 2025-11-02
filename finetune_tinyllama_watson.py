"""
Fine-tune TinyLlama 1.1B on Watson conversations.

This uses a pre-trained 1.1B parameter model (trained on 3 trillion tokens!)
and fine-tunes it on your Watson dataset for comparison with your from-scratch models.

Expected results:
- Much better than 48M/85M models (pre-trained on way more data)
- Faster training (only fine-tuning, not from scratch)
- Good baseline for "what's possible" with small models

Hardware requirements:
- ~8-10GB GPU memory (fits comfortably on 16GB)
- ~10-15 minutes fine-tuning time
"""

import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset

def main():
    # Configuration
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Pre-trained 1.1B model
    output_dir = "out-tinyllama-watson"
    watson_data_path = "data/watson_finetune/watson_conversations.txt"

    # Check if Watson data exists
    if not os.path.exists(watson_data_path):
        print(f"Error: Watson data not found at {watson_data_path}")
        print("Looking for alternative location...")
        # Try to find it
        import glob
        watson_files = glob.glob("**/watson*.txt", recursive=True)
        if watson_files:
            watson_data_path = watson_files[0]
            print(f"Found Watson data at: {watson_data_path}")
        else:
            print("Could not find Watson conversation file.")
            print("Please ensure watson_conversations.txt exists in data/watson_finetune/")
            return

    print(f"Loading model: {model_name}")
    print("This will download ~2GB if not cached...")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Set padding token (TinyLlama uses special tokens differently)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,  # Use bfloat16 to avoid gradient scaler issues
        device_map="auto",  # Automatically use GPU
    )

    print(f"Model loaded. Parameters: {model.num_parameters():,}")

    # Load Watson conversations
    print(f"\nLoading Watson data from: {watson_data_path}")

    # Read the raw text file
    with open(watson_data_path, 'r', encoding='utf-8') as f:
        watson_text = f.read()

    # Split into train/val (95/5 split like your other datasets)
    lines = watson_text.strip().split('\n\n')  # Assuming conversations separated by blank lines
    split_idx = int(len(lines) * 0.95)

    train_text = '\n\n'.join(lines[:split_idx])
    val_text = '\n\n'.join(lines[split_idx:])

    print(f"Train conversations: {split_idx}")
    print(f"Val conversations: {len(lines) - split_idx}")

    # Save splits temporarily
    os.makedirs("temp_watson_data", exist_ok=True)
    with open("temp_watson_data/train.txt", 'w') as f:
        f.write(train_text)
    with open("temp_watson_data/val.txt", 'w') as f:
        f.write(val_text)

    # Load as HuggingFace dataset
    dataset = load_dataset('text', data_files={
        'train': 'temp_watson_data/train.txt',
        'validation': 'temp_watson_data/val.txt'
    })

    # Tokenize function
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,  # Match your block_size
            padding="max_length",
        )

    print("\nTokenizing dataset...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,  # Few epochs to avoid overfitting small dataset
        per_device_train_batch_size=4,  # Small batch for stability
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,  # Effective batch = 16
        learning_rate=2e-5,  # Low LR for fine-tuning
        weight_decay=0.01,
        warmup_steps=50,
        logging_dir=f'{output_dir}/logs',
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=100,
        save_total_limit=2,
        bf16=True,  # Use bfloat16 instead of fp16 (avoids gradient scaler issues)
        report_to="none",  # Disable wandb for simplicity
        load_best_model_at_end=True,
    )

    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
    )

    print("\n" + "="*70)
    print("Starting fine-tuning...")
    print("="*70)

    # Fine-tune
    trainer.train()

    # Save final model
    print("\nSaving final model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "="*70)
    print("Fine-tuning complete!")
    print("="*70)
    print(f"Model saved to: {output_dir}")
    print(f"\nTo test, run:")
    print(f"  python chat_huggingface.py {output_dir}")

    # Clean up temp files
    import shutil
    shutil.rmtree("temp_watson_data")

if __name__ == "__main__":
    main()
