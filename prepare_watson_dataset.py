"""
Prepare Watson conversations dataset for fine-tuning.

Takes watson_conversations.txt (H: question, Watson: answer format)
and prepares it for fine-tuning the pretrained model.
"""

import os
import pickle
import numpy as np
import tiktoken

def prepare_watson_dataset():
    """Prepare Watson conversation dataset using tiktoken (same as training data)"""

    # Use tiktoken GPT-2 encoding
    print("Using tiktoken GPT-2 encoding (BPE tokenizer)...")
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab

    print(f"Vocabulary size: {vocab_size}")

    # Read Watson conversations
    watson_file = 'data/public_domain_stories/watson_conversations.txt'
    if not os.path.exists(watson_file):
        print(f"ERROR: {watson_file} not found!")
        return

    with open(watson_file, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"\nTotal characters: {len(text):,}")

    # Encode using tiktoken
    encoded_tokens = enc.encode(text)
    print(f"Total tokens: {len(encoded_tokens):,}")

    # Split 90/10 train/val
    n = len(encoded_tokens)
    train_ids = encoded_tokens[:int(n*0.9)]
    val_ids = encoded_tokens[int(n*0.9):]

    print(f"\nTrain tokens: {len(train_ids):,}")
    print(f"Val tokens: {len(val_ids):,}")

    # Save as binary files
    os.makedirs('data/watson_finetune', exist_ok=True)

    train_ids = np.array(train_ids, dtype=np.uint16)
    val_ids = np.array(val_ids, dtype=np.uint16)

    train_ids.tofile('data/watson_finetune/train.bin')
    val_ids.tofile('data/watson_finetune/val.bin')

    # Save meta.pkl with tiktoken info
    meta = {
        'vocab_size': vocab_size,
        'tokenizer': 'tiktoken',
        'encoding': 'gpt2',
        'source': 'watson_finetune',
    }
    with open('data/watson_finetune/meta.pkl', 'wb') as f:
        pickle.dump(meta, f)

    print("\n" + "="*80)
    print("WATSON CONVERSATIONS DATASET PREPARED")
    print("="*80)
    print(f"Location: data/watson_finetune/")
    print(f"  train.bin: {len(train_ids):,} tokens")
    print(f"  val.bin: {len(val_ids):,} tokens")
    print(f"  meta.pkl: tiktoken gpt2 encoding ({vocab_size} vocab)")
    print("\nNext steps:")
    print("  1. Create config file: config/finetune_watson.py")
    print("  2. Prepare checkpoint: python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-watson")
    print("  3. Fine-tune: python train.py config/finetune_watson.py")
    print("="*80)

if __name__ == '__main__':
    prepare_watson_dataset()
