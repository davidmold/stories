"""
Prepare public domain stories using tiktoken (BPE tokenization).
This is much more efficient than word-level tokenization.

Uses GPT-2 tokenizer (cl100k_base encoding) which has 50,257 tokens.
"""

import os
import pickle
import numpy as np
import tiktoken

def main():
    print("="*80)
    print("PREPARING PUBLIC DOMAIN STORIES (TikToken BPE)")
    print("="*80)

    # Read combined stories
    input_file = os.path.join(os.path.dirname(__file__), 'combined_stories.txt')

    if not os.path.exists(input_file):
        print(f"\n✗ Error: {input_file} not found!")
        print("Please run: python combine_curated_books.py first")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"\nTotal characters: {len(text):,}")

    # Initialize tiktoken encoder
    # Using gpt2 encoding (same as GPT-2, vocab size = 50,257)
    print("\nInitializing tiktoken (GPT-2 encoding)...")
    enc = tiktoken.get_encoding("gpt2")

    print(f"Vocabulary size: {enc.n_vocab:,} (fixed BPE)")

    # Encode the entire text
    print("\nTokenizing with BPE...")
    tokens = enc.encode(text)
    print(f"Total tokens: {len(tokens):,}")

    # Character-to-token ratio
    chars_per_token = len(text) / len(tokens)
    print(f"Characters per token: {chars_per_token:.2f}")
    print(f"Compression ratio: {chars_per_token:.1f}x vs character-level")

    # Show some examples
    print("\nTokenization examples:")
    sample_texts = [
        "Hello, world!",
        "Sherlock Holmes",
        "It was the best of times",
        "uncommonly"
    ]
    for sample in sample_texts:
        tokens_sample = enc.encode(sample)
        decoded = enc.decode(tokens_sample)
        print(f"  '{sample}' → {tokens_sample} → '{decoded}'")

    # Create train and validation splits (90/10)
    n = len(tokens)
    train_tokens = tokens[:int(n*0.9)]
    val_tokens = tokens[int(n*0.9):]

    print(f"\nTrain tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")

    # Export to binary files
    # tiktoken uses the full range of token IDs up to ~50k, so we need uint16
    train_ids = np.array(train_tokens, dtype=np.uint16)
    val_ids = np.array(val_tokens, dtype=np.uint16)

    output_dir = os.path.dirname(__file__)
    train_ids.tofile(os.path.join(output_dir, 'train.bin'))
    val_ids.tofile(os.path.join(output_dir, 'val.bin'))

    print(f"\nTrain file size: {train_ids.nbytes / (1024*1024):.1f} MB")
    print(f"Val file size: {val_ids.nbytes / (1024*1024):.1f} MB")

    # Save metadata
    meta = {
        'vocab_size': enc.n_vocab,
        'tokenizer': 'tiktoken',
        'encoding': 'gpt2',
        'source': 'public_domain_stories',
        # We don't store itos/stoi since tiktoken handles that internally
    }
    with open(os.path.join(output_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    print("\n" + "="*80)
    print("PUBLIC DOMAIN STORIES DATASET PREPARED")
    print("="*80)
    print(f"Tokenization: BPE (tiktoken gpt2)")
    print(f"Vocab size: {enc.n_vocab:,} (fixed)")
    print(f"Train tokens: {len(train_tokens):,}")
    print(f"Val tokens: {len(val_tokens):,}")
    print()
    print("Benefits vs word-level:")
    print(f"  ✓ Fixed vocab size: 50,257 (vs 69,328 word-level)")
    print(f"  ✓ Better rare word handling (subword tokenization)")
    print(f"  ✓ More efficient: {chars_per_token:.2f} chars/token")
    print(f"  ✓ Industry-standard BPE encoding")
    print()
    print("To train:")
    print("  python train.py config/train_stories.py")
    print()
    print("Note: You'll need to update your sampling/testing code to use:")
    print("  import tiktoken")
    print("  enc = tiktoken.get_encoding('gpt2')")
    print("  tokens = enc.encode(text)")
    print("  text = enc.decode(tokens)")
    print("="*80)

if __name__ == '__main__':
    main()
