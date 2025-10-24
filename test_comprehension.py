"""
Test model comprehension across all 8 public domain books.
"""

import os
import sys
import re
import torch
import tiktoken
from model import GPT, GPTConfig
from contextlib import nullcontext

# Comprehensive test questions across all books
comprehension_tests = {
    "Alice in Wonderland": {
        "Characters": [
            ("Q: Who is Alice?", ["girl", "person", "child", "young"]),
            ("Q: What is the Cheshire Cat?", ["cat", "disappear", "grin", "animal"]),
            ("Q: What is the White Rabbit?", ["rabbit", "animal"]),
            ("Q: Who is the Mad Hatter?", ["person", "hatter", "man", "tea"]),
        ],
        "Events": [
            ("Q: Can the Cheshire Cat disappear?", ["yes", "can", "disappear"]),
            ("Q: Does Alice grow and shrink?", ["yes", "grow", "shrink", "size"]),
            ("Q: Can animals talk in Wonderland?", ["yes", "can", "talk"]),
        ],
    },

    "Pride and Prejudice": {
        "Characters": [
            ("Q: Who is Elizabeth Bennet?", ["woman", "daughter", "lady", "person"]),
            ("Q: Who is Mr. Darcy?", ["man", "gentleman", "person"]),
        ],
        "Events": [
            ("Q: Does Elizabeth marry Mr. Darcy?", ["yes", "marry", "wed"]),
            ("Q: Is Mr. Darcy rich?", ["yes", "wealthy", "rich"]),
        ],
    },

    "Sherlock Holmes": {
        "Characters": [
            ("Q: Who is Sherlock Holmes?", ["detective", "man", "person"]),
            ("Q: Who is Dr. Watson?", ["doctor", "friend", "person", "man"]),
        ],
        "Events": [
            ("Q: Can Sherlock Holmes solve mysteries?", ["yes", "can", "solve"]),
            ("Q: Is Sherlock Holmes a detective?", ["yes", "detective"]),
        ],
    },

    "Dorian Gray": {
        "Characters": [
            ("Q: Who is Dorian Gray?", ["man", "young", "person"]),
        ],
        "Events": [
            ("Q: Does Dorian stay young?", ["yes", "young", "stays"]),
            ("Q: What is special about Dorian's portrait?", ["ages", "changes", "portrait"]),
        ],
    },

    "Moby Dick": {
        "Characters": [
            ("Q: Who is Captain Ahab?", ["captain", "man", "person"]),
            ("Q: What is Moby Dick?", ["whale", "white"]),
            ("Q: Who is Ishmael?", ["narrator", "person", "man"]),
        ],
        "Events": [
            ("Q: Is Moby Dick a whale?", ["yes", "whale"]),
        ],
    },

    "Frankenstein": {
        "Characters": [
            ("Q: Who is Victor Frankenstein?", ["scientist", "man", "person", "doctor"]),
        ],
        "Events": [
            ("Q: What does Frankenstein create?", ["creature", "monster", "being"]),
            ("Q: Is the creature alive?", ["yes", "alive", "living"]),
        ],
    },

    "A Tale of Two Cities": {
        "Characters": [
            ("Q: Who is Sydney Carton?", ["man", "person", "lawyer"]),
        ],
        "Events": [
            ("Q: What are the two cities?", ["London", "Paris", "cities"]),
            ("Q: Does Sydney Carton sacrifice himself?", ["yes", "sacrifice"]),
        ],
    },

    "Aesop's Fables": {
        "General": [
            ("Q: What are Aesop's Fables?", ["stories", "fables", "tales"]),
            ("Q: Do animals talk in the fables?", ["yes", "talk", "speak"]),
        ],
    },
}

def load_and_test(checkpoint_path):
    print(f"Testing: {checkpoint_path}\n")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = GPT(GPTConfig(**checkpoint['model_args']))
    state_dict = checkpoint['model']
    for k in list(state_dict.keys()):
        if k.startswith('_orig_mod.'):
            state_dict[k[10:]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval().to(device)

    # Get model size
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M\n")

    # Use tiktoken
    print("Using tiktoken GPT-2 encoding (BPE tokenizer)...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s)
    decode = lambda l: enc.decode(l)

    print("="*80)
    print("PUBLIC DOMAIN STORIES COMPREHENSION TEST")
    print("="*80)

    total, passed = 0, 0

    for book, categories in comprehension_tests.items():
        print(f"\n{'='*80}")
        print(f"{book.upper()}")
        print(f"{'='*80}")

        book_total, book_passed = 0, 0

        for category, test_list in categories.items():
            print(f"\n{category}")
            print("─"*80)

            for query, expected in test_list:
                total += 1
                book_total += 1

                # Encode
                ids = encode(query)
                x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]

                # Generate
                with torch.no_grad():
                    y = model.generate(x, 80, temperature=0.7)

                # Decode
                answer = decode(y[0, len(ids):].tolist())
                answer = answer.split('\n')[0].split('Q:')[0].strip()

                # Check
                correct = any(kw.lower() in answer.lower() for kw in expected)
                if correct:
                    passed += 1
                    book_passed += 1

                symbol = "✓" if correct else "✗"
                print(f"{symbol} {query}")
                print(f"   {answer[:100]}")

        print(f"\n{book}: {book_passed}/{book_total} = {book_passed/book_total*100:.1f}%")

    print("\n" + "="*80)
    print(f"OVERALL: {passed}/{total} = {passed/total*100:.1f}%")
    print("="*80)

    return passed, total

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python test_comprehension.py <checkpoint_path>")
        print("\nExamples:")
        print("  python test_comprehension.py out-stories-40m/ckpt.pt")
        print("  python test_comprehension.py out-stories-qa/ckpt.pt")
        sys.exit(1)

    checkpoint = sys.argv[1]

    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint not found: {checkpoint}")
        sys.exit(1)

    load_and_test(checkpoint)
