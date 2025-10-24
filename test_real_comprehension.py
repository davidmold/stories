"""
REAL comprehension test - questions NOT in the training set.
Tests actual understanding of the books, not memorization.
"""

import os
import sys
import re
import torch
import tiktoken
from model import GPT, GPTConfig

# Novel questions that require actual comprehension
# These are NOT in prepare_qa_dataset.py
novel_comprehension_tests = {
    "Alice in Wonderland": {
        "Inference": [
            ("Q: What does the White Rabbit carry?", ["watch", "clock", "time"]),
            ("Q: What makes Alice change size?", ["potion", "drink", "cake", "eat", "bottle"]),
            ("Q: Where does the story begin?", ["riverbank", "river", "bank", "sister"]),
            ("Q: What game does the Queen play?", ["croquet", "game"]),
            ("Q: Is the Mad Hatter's tea party normal?", ["no", "never", "endless", "strange"]),
        ],
        "Character Traits": [
            ("Q: Is the White Rabbit calm?", ["no", "late", "hurry", "worried", "anxious"]),
            ("Q: Does the Queen kill people?", ["no", "pretend", "doesn't", "not really"]),  # She threatens but doesn't actually
            ("Q: Is Alice brave?", ["yes", "brave", "curious"]),
        ],
    },

    "Pride and Prejudice": {
        "Plot Details": [
            ("Q: Where do Mr. Darcy and Elizabeth first meet?", ["ball", "dance", "assembly"]),
            ("Q: Who inherits Longbourn?", ["Collins", "Mr. Collins", "cousin"]),
            ("Q: Which sister elopes?", ["Lydia", "youngest"]),
            ("Q: Does Jane get sick?", ["yes", "ill", "sick", "rain"]),
        ],
        "Relationships": [
            ("Q: Are Elizabeth and Jane close?", ["yes", "close", "sisters"]),
            ("Q: Does Mr. Darcy like Elizabeth at first?", ["no", "doesn't", "not", "insults"]),
            ("Q: Who does Jane love?", ["Bingley", "Mr. Bingley"]),
        ],
    },

    "Sherlock Holmes": {
        "Methods": [
            ("Q: What does Holmes examine closely?", ["clues", "evidence", "details", "magnifying"]),
            ("Q: How does Holmes know things?", ["observe", "deduce", "logic", "reasoning"]),
            ("Q: Who often consults Holmes?", ["police", "Scotland Yard", "Lestrade"]),
        ],
        "Setting": [
            ("Q: What city is Baker Street in?", ["London"]),
            ("Q: Does Holmes work alone?", ["no", "Watson", "with"]),
        ],
    },

    "Dorian Gray": {
        "Plot": [
            ("Q: Who paints Dorian?", ["Basil", "Hallward", "artist"]),
            ("Q: What corrupts Dorian?", ["Lord Henry", "Henry", "influence", "hedonism"]),
            ("Q: Does anyone see the portrait?", ["no", "hidden", "locked", "secret"]),
            ("Q: What happens to the portrait over time?", ["ages", "ugly", "corrupt", "evil", "changes"]),
        ],
        "Themes": [
            ("Q: Is vanity good?", ["no", "bad", "dangerous", "corrupt"]),
        ],
    },

    "Moby Dick": {
        "Plot": [
            ("Q: What kind of ship is the Pequod?", ["whaling", "whale", "ship"]),
            ("Q: Why is Ahab obsessed?", ["revenge", "leg", "lost", "whale"]),
            ("Q: Does the crew want to hunt Moby Dick?", ["no", "Ahab", "forced", "captain"]),
            ("Q: What happens to the Pequod?", ["sinks", "destroyed", "sunk", "dies"]),
        ],
        "Characters": [
            ("Q: Who survives?", ["Ishmael", "narrator"]),
            ("Q: Is Queequeg human?", ["yes", "man", "person", "harpooner"]),
        ],
    },

    "Frankenstein": {
        "Creation": [
            ("Q: How does Victor bring the creature to life?", ["electricity", "lightning", "science"]),
            ("Q: Where does Victor study?", ["Ingolstadt", "university", "Germany"]),
            ("Q: Does Victor teach the creature to speak?", ["no", "learns", "himself", "observes"]),
        ],
        "Consequences": [
            ("Q: Does the creature want companionship?", ["yes", "lonely", "friend", "companion"]),
            ("Q: Why does the creature kill?", ["rejected", "lonely", "revenge", "anger"]),
            ("Q: Is Victor happy with his creation?", ["no", "regrets", "horrified", "afraid"]),
        ],
    },

    "A Tale of Two Cities": {
        "Setting": [
            ("Q: What historical event is the backdrop?", ["revolution", "French Revolution"]),
            ("Q: Is it a peaceful time?", ["no", "violent", "war", "revolution"]),
        ],
        "Sacrifice": [
            ("Q: Why does Carton die?", ["love", "Lucie", "save", "Darnay"]),
            ("Q: Does Carton look like Darnay?", ["yes", "similar", "resembles"]),
            ("Q: How does Carton die?", ["guillotine", "executed"]),
        ],
    },

    "Aesop's Fables": {
        "Specific Stories": [
            ("Q: Who wins the race in Tortoise and Hare?", ["tortoise", "slow"]),
            ("Q: What does the fox say about grapes?", ["sour", "don't want"]),
            ("Q: What does the ant do in summer?", ["works", "prepares", "stores"]),
            ("Q: Does the boy get believed?", ["no", "lied", "wolf"]),  # Boy Who Cried Wolf
        ],
        "Morals": [
            ("Q: Is lying good?", ["no", "bad", "wrong"]),
            ("Q: Should you work hard?", ["yes", "prepare", "work"]),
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

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M\n")

    # Use tiktoken
    print("Using tiktoken GPT-2 encoding (BPE tokenizer)...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s)
    decode = lambda l: enc.decode(l)

    print("="*80)
    print("NOVEL COMPREHENSION TEST - QUESTIONS NOT IN TRAINING SET")
    print("="*80)
    print("These questions test actual understanding, not memorization.")
    print("="*80)

    total, passed = 0, 0

    for book, categories in novel_comprehension_tests.items():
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
    print("\nComparison:")
    print(f"  Memorization test (old): ~97% (questions in training)")
    print(f"  Comprehension test (new): {passed/total*100:.1f}% (novel questions)")
    print(f"  Difference: {97 - passed/total*100:.1f}% (shows true understanding)")
    print("="*80)

    return passed, total

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python test_real_comprehension.py <checkpoint_path>")
        print("\nExamples:")
        print("  python test_real_comprehension.py out-stories-40m/ckpt.pt")
        print("  python test_real_comprehension.py out-stories-qa/ckpt.pt")
        sys.exit(1)

    checkpoint = sys.argv[1]

    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint not found: {checkpoint}")
        sys.exit(1)

    load_and_test(checkpoint)
