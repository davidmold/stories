#!/usr/bin/env python3
"""
Simple script to download GPT-2 Medium and save it ready for fine-tuning.
Uses transformers library directly to avoid architecture mismatches.
"""

import os
import torch

def main():
    print("="*70)
    print("DOWNLOADING GPT-2 MEDIUM")
    print("="*70)
    print()

    from transformers import GPT2LMHeadModel

    print("Downloading GPT-2 Medium from HuggingFace...")
    model = GPT2LMHeadModel.from_pretrained('gpt2-medium')

    print("✓ Downloaded successfully!")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print()

    # Create output directory
    out_dir = 'out-watson-gpt2medium-hf'
    os.makedirs(out_dir, exist_ok=True)

    # Save in HuggingFace format (we'll use transformers for fine-tuning)
    print("Saving model...")
    model.save_pretrained(out_dir)

    # Also save tokenizer
    from transformers import GPT2Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2-medium')
    tokenizer.save_pretrained(out_dir)

    print(f"✓ Saved to: {out_dir}")
    print()

    print("="*70)
    print("READY!")
    print("="*70)
    print()
    print("The model is downloaded but your custom nanoGPT architecture")
    print("(GQA, RMSNorm) is incompatible with standard GPT-2.")
    print()
    print("Options:")
    print("  1. Use your 40M model for Watson (after it finishes training)")
    print("  2. Train a larger custom model from scratch (takes days)")
    print("  3. Use HuggingFace Trainer for GPT-2 Medium (different codebase)")
    print()
    print("="*70)

if __name__ == '__main__':
    main()
