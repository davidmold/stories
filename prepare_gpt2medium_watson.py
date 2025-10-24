#!/usr/bin/env python3
"""
Download GPT-2 Medium and prepare it for Watson fine-tuning.

This script:
1. Downloads GPT-2 Medium (350M params) from HuggingFace
2. Converts it to our format
3. Saves it ready for fine-tuning

Run this once before fine-tuning.
"""

import os
import torch
from model import GPT, GPTConfig

def main():
    print("="*70)
    print("PREPARING GPT-2 MEDIUM FOR WATSON FINE-TUNING")
    print("="*70)
    print()

    print("Step 1: Downloading GPT-2 Medium from HuggingFace...")
    print("(This will take a few minutes on first run)")
    print()

    # Create standard GPT-2 Medium config (no custom optimizations)
    # This ensures compatibility with HuggingFace weights
    config_args = {
        'n_layer': 24,
        'n_head': 16,
        'n_embd': 1024,
        'vocab_size': 50257,
        'block_size': 1024,
        'bias': True,
        'dropout': 0.1,
    }

    # Manually load from HuggingFace to avoid architecture mismatch
    from transformers import GPT2LMHeadModel

    print("Downloading GPT-2 Medium weights...")
    model_hf = GPT2LMHeadModel.from_pretrained('gpt2-medium')

    print("Creating compatible model...")
    config = GPTConfig(**config_args)
    model = GPT(config)

    # Copy weights from HuggingFace model
    print("Transferring weights...")
    sd = model.state_dict()
    sd_hf = model_hf.state_dict()

    # Map HuggingFace keys to our keys
    # HuggingFace uses 'h' for blocks, we use 'h'
    # Both use same structure, just need to handle transposed weights

    # Transpose certain weights for compatibility
    transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

    for k in sd.keys():
        # Skip attention bias (we create our own)
        if k.endswith('.attn.bias'):
            continue

        # Get corresponding HF key
        k_hf = k

        # Copy weight
        if any(k.endswith(w) for w in transposed):
            # Transpose conv1d weights
            with torch.no_grad():
                sd[k].copy_(sd_hf[k_hf].t())
        else:
            # Direct copy
            with torch.no_grad():
                sd[k].copy_(sd_hf[k_hf])

    model.load_state_dict(sd)

    print("✓ GPT-2 Medium loaded successfully!")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print()

    print("Step 2: Saving checkpoint for fine-tuning...")

    # Create output directory
    out_dir = 'out-watson-gpt2medium'
    os.makedirs(out_dir, exist_ok=True)

    # Save checkpoint in our format
    checkpoint = {
        'model': model.state_dict(),
        'model_args': config_args,
        'iter_num': 0,
        'best_val_loss': float('inf'),
        'config': {
            'dataset': 'watson_finetune',
            'batch_size': 4,
            'block_size': 256,
        },
    }

    checkpoint_path = os.path.join(out_dir, 'ckpt.pt')
    torch.save(checkpoint, checkpoint_path)

    print(f"✓ Checkpoint saved to: {checkpoint_path}")
    print()

    print("="*70)
    print("READY FOR FINE-TUNING!")
    print("="*70)
    print()
    print("Next steps:")
    print("  1. Run fine-tuning:")
    print("       python train.py config/finetune_watson_gpt2medium.py")
    print()
    print("  2. Chat with fine-tuned Watson model:")
    print("       python chat.py out-watson-gpt2medium/ckpt.pt")
    print()
    print("="*70)

if __name__ == '__main__':
    main()
