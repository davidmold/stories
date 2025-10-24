#!/usr/bin/env python3
"""
Interactive chat with your trained GPT model.

Usage:
  python chat.py <checkpoint_path>

Examples:
  python chat.py out-stories-40m/ckpt.pt          # Pretrained on books
  python chat.py out-stories-qa/ckpt.pt           # Fine-tuned on Q&A
  python chat.py out-watson/ckpt.pt               # Fine-tuned on Watson conversations
"""

import os
import sys
import pickle
import torch
import tiktoken
from model import GPT, GPTConfig
import re

def load_model(checkpoint_path, device='cuda'):
    """Load the model from checkpoint"""
    print(f"Loading model from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Create model
    model_args = checkpoint['model_args']
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

    # Load state dict (handle compiled models)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    print(f"Model loaded: {model_args['n_layer']} layers, {model_args['n_embd']} dimensions")

    return model, model_args

def setup_tokenizer():
    """Setup tiktoken tokenizer"""
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s)
    decode = lambda l: enc.decode(l)
    return encode, decode

def generate(model, prompt_ids, max_new_tokens=200, temperature=0.8, top_k=40, device='cuda', decode_fn=None):
    """Generate text from the model"""
    model.eval()

    # Convert to tensor
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Generate
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context if needed
            x_cond = x if x.size(1) <= model.config.block_size else x[:, -model.config.block_size:]

            # Forward pass
            logits, _ = model(x_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # Sample
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            x = torch.cat((x, next_token), dim=1)

            # Check for stopping conditions (decode recent text)
            if decode_fn is not None:
                recent_tokens = x[0, -min(10, x.size(1)):].tolist()
                recent_text = decode_fn(recent_tokens)

                # Stop if we detect a new question starting with "H:" or "Q:"
                if ('H:' in recent_text or 'Q:' in recent_text) and len(x[0]) > len(prompt_ids) + 10:
                    # New question starting (don't continue into next question)
                    break

    return x[0].tolist()

def chat_loop(model, encode, decode, device='cuda'):
    """Interactive chat loop"""
    print("\n" + "="*80)
    print("INTERACTIVE CHAT MODE")
    print("="*80)
    print("\nCommands:")
    print("  Type your question and press Enter")
    print("  'Q: <question>' for Q&A format (recommended for fine-tuned models)")
    print("  'exit' or 'quit' to exit")
    print("  'temp <value>' to change temperature (default: 0.8)")
    print("  'tokens <value>' to change max tokens (default: 200)")
    print("="*80 + "\n")

    temperature = 0.8
    max_tokens = 200

    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break

            if user_input.lower().startswith('temp '):
                try:
                    temperature = float(user_input.split()[1])
                    print(f"Temperature set to: {temperature}")
                    continue
                except:
                    print("Usage: temp <value>")
                    continue

            if user_input.lower().startswith('tokens '):
                try:
                    max_tokens = int(user_input.split()[1])
                    print(f"Max tokens set to: {max_tokens}")
                    continue
                except:
                    print("Usage: tokens <value>")
                    continue

            # Encode the prompt
            prompt_ids = encode(user_input)

            if not prompt_ids:
                print("Error: Could not encode your input")
                continue

            # Generate response
            print("\nModel: ", end='', flush=True)
            output_ids = generate(model, prompt_ids, max_new_tokens=max_tokens,
                                temperature=temperature, device=device, decode_fn=decode)

            # Decode and print
            response = decode(output_ids)
            print(response)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    checkpoint_path = sys.argv[1]

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model and tokenizer
    model, model_args = load_model(checkpoint_path, device)

    print("Using tiktoken GPT-2 encoding (BPE tokenizer)...")
    encode, decode = setup_tokenizer()

    # Determine model type from path
    if 'qa' in checkpoint_path.lower():
        model_type = "Q&A fine-tuned"
        print("\nTip: Start your questions with 'Q: ' for best results")
    elif 'watson' in checkpoint_path.lower():
        model_type = "Watson conversational"
        print("\nTip: Ask Watson about his life, Holmes, or cases")
    else:
        model_type = "Book pretrained"
        print("\nTip: Try asking questions or providing story prompts")

    print(f"Model type: {model_type}")

    # Start chat
    chat_loop(model, encode, decode, device)

if __name__ == '__main__':
    main()
