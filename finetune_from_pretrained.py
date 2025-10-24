"""
Fine-tune from pretrained model checkpoint.

This script loads a pretrained model and prepares it for fine-tuning
by initializing a fresh optimizer while keeping the model weights.

Usage:
  python finetune_from_pretrained.py <pretrained_ckpt> <output_dir>

Example:
  python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa
"""

import os
import sys
import torch
import pickle
from model import GPT, GPTConfig

def prepare_finetune_checkpoint(pretrained_path, output_dir):
    """Load pretrained model and save as fresh checkpoint for fine-tuning"""

    if not os.path.exists(pretrained_path):
        print(f"ERROR: Pretrained checkpoint not found: {pretrained_path}")
        return False

    print(f"Loading pretrained model from: {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location='cpu')

    # Extract model
    model_args = checkpoint['model_args']
    print(f"\nModel configuration:")
    for k, v in model_args.items():
        print(f"  {k}: {v}")

    # Create fresh checkpoint (without optimizer state)
    fresh_checkpoint = {
        'model': checkpoint['model'],
        'model_args': model_args,
        'iter_num': 0,
        'best_val_loss': float('inf'),
        'config': {},  # Will be filled by training script
    }

    # Save to output directory
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'ckpt.pt')

    torch.save(fresh_checkpoint, output_path)
    print(f"\n✓ Saved fresh checkpoint for fine-tuning: {output_path}")
    print(f"\nNow run fine-tuning with:")
    print(f"  python train.py config/finetune_qa.py")
    print(f"\nMake sure config/finetune_qa.py has:")
    print(f"  out_dir = '{output_dir}'")
    print(f"  init_from = 'resume'")

    return True

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python finetune_from_pretrained.py <pretrained_ckpt> <output_dir>")
        print("\nExample:")
        print("  python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa")
        sys.exit(1)

    pretrained_path = sys.argv[1]
    output_dir = sys.argv[2]

    prepare_finetune_checkpoint(pretrained_path, output_dir)
