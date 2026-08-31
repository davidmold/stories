"""
Pre-tokenize chess training data and save to disk.

This processes the JSONL files once and saves tokenized Arrow format datasets.
Benefits:
- Faster training startup (no on-the-fly tokenization)
- Resumable training (if it crashes, don't re-tokenize)
- Consistent dataset across runs

Usage:
    python scripts/preprocess_chess_dataset.py \
        --input-dir data/chess_standard_finetune \
        --output-dir data/chess_standard_finetune_processed \
        --model meta-llama/Llama-3.2-3B-Instruct
"""

import argparse
from pathlib import Path
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import os


def preprocess_dataset(input_dir, output_dir, model_name, max_length=256):
    """
    Tokenize and save chess dataset.

    Args:
        input_dir: Directory containing train.jsonl and val.jsonl
        output_dir: Directory to save processed dataset
        model_name: HuggingFace model name for tokenizer
        max_length: Maximum sequence length
    """
    print("=" * 70)
    print("Chess Dataset Preprocessing")
    print("=" * 70)
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Model: {model_name}")
    print(f"Max length: {max_length}")
    print()

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Check input files exist
    train_file = Path(input_dir) / "train.jsonl"
    val_file = Path(input_dir) / "val.jsonl"

    if not train_file.exists():
        print(f"✗ Error: {train_file} not found")
        return

    if not val_file.exists():
        print(f"✗ Error: {val_file} not found")
        return

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"✓ Tokenizer loaded")
    print(f"  Vocab size: {len(tokenizer)}")
    print(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    print()

    # Load raw dataset
    print("Loading raw dataset...")
    dataset = load_dataset("json", data_files={
        "train": str(train_file),
        "validation": str(val_file)
    })

    print(f"✓ Dataset loaded")
    print(f"  Train samples: {len(dataset['train']):,}")
    print(f"  Val samples: {len(dataset['validation']):,}")
    print()

    # Define tokenization function
    def tokenize_function(examples):
        """Tokenize text and add labels."""
        # Get text field
        texts = examples["text"]

        # Tokenize
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,  # Don't pad here, do it dynamically during training
            return_tensors=None,  # Return lists, not tensors
        )

        # Add labels (same as input_ids for causal LM)
        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    # Tokenize datasets
    print("Tokenizing train set...")
    tokenized_train = dataset["train"].map(
        tokenize_function,
        batched=True,
        batch_size=1000,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing train",
    )

    print("\nTokenizing validation set...")
    tokenized_val = dataset["validation"].map(
        tokenize_function,
        batched=True,
        batch_size=1000,
        remove_columns=dataset["validation"].column_names,
        desc="Tokenizing val",
    )

    print()

    # Show statistics
    train_lengths = [len(x) for x in tokenized_train["input_ids"]]
    val_lengths = [len(x) for x in tokenized_val["input_ids"]]

    print("Tokenization statistics:")
    print(f"  Train - Avg length: {sum(train_lengths)/len(train_lengths):.1f}")
    print(f"  Train - Max length: {max(train_lengths)}")
    print(f"  Train - Min length: {min(train_lengths)}")
    print(f"  Val - Avg length: {sum(val_lengths)/len(val_lengths):.1f}")
    print(f"  Val - Max length: {max(val_lengths)}")
    print(f"  Val - Min length: {min(val_lengths)}")
    print()

    # Save to disk
    print(f"Saving processed dataset to {output_path}...")
    tokenized_train.save_to_disk(output_path / "train")
    tokenized_val.save_to_disk(output_path / "val")

    # Calculate disk usage
    import shutil
    train_size = sum(f.stat().st_size for f in (output_path / "train").rglob('*') if f.is_file())
    val_size = sum(f.stat().st_size for f in (output_path / "val").rglob('*') if f.is_file())
    total_size_mb = (train_size + val_size) / (1024 * 1024)

    print(f"✓ Dataset saved")
    print(f"  Train: {output_path / 'train'}")
    print(f"  Val: {output_path / 'val'}")
    print(f"  Total size: {total_size_mb:.1f} MB")
    print()

    print("=" * 70)
    print("✓ PREPROCESSING COMPLETE")
    print("=" * 70)
    print("\nTo use this dataset, update your training script:")
    print(f"  from datasets import load_from_disk")
    print(f"  dataset = {{")
    print(f"      'train': load_from_disk('{output_path / 'train'}'),")
    print(f"      'validation': load_from_disk('{output_path / 'val'}')")
    print(f"  }}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize chess dataset")
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing train.jsonl and val.jsonl"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save processed dataset"
    )
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="HuggingFace model name for tokenizer"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum sequence length (default: 256)"
    )

    args = parser.parse_args()

    preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        max_length=args.max_length
    )


if __name__ == "__main__":
    main()
