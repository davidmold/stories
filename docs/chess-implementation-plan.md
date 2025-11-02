# Human-Like Chess Player - Implementation Plan

## Project Goal

Fine-tune a small LLM to play chess like an average human (~1200-1600 Elo), optimized for:
- **Human-like mistakes** (believable blunders, not random)
- **Chess960 competence** (no opening book memorization)
- **Explainable moves** (can describe its thinking)
- **Controllable skill level** (via ELO tokens)

## Hardware Constraints

**Your Setup:**
- 32GB RAM (excellent for data processing)
- 16GB NVIDIA RTX 5060 (Ampere architecture, supports BF16)
- Fast iteration required (hours, not days)

**Optimal Model Choice: Llama 3.2 3B Instruct**

Why:
- ✅ 3B parameters fits comfortably in 16GB with 4-bit quantization
- ✅ Instruct-tuned (follows formats well)
- ✅ Recent architecture (good generalization)
- ✅ Fast training (~2-4 hours for full fine-tune)
- ✅ Better than Mistral-7B for instruction following
- ✅ Open license (can use commercially)

**Alternative:** TinyLlama 1.1B (faster training, slightly lower quality)

## Implementation Phases

### Phase 0: Environment Setup (30 minutes)

**Install dependencies:**
```bash
pip install transformers peft trl bitsandbytes accelerate
pip install python-chess datasets
pip install wandb  # optional: for tracking
```

**Verify GPU capabilities:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
```

---

### Phase 1: Data Preparation (2-3 hours)

**Step 1.1: Extract positions from PGN**

Create `prepare_chess_data.py`:

```python
import chess.pgn
import chess
import json
from pathlib import Path
from tqdm import tqdm

def extract_positions(pgn_path, output_path, min_elo=800, max_elo=2000,
                      skip_opening_plies=8, max_games=50000):
    """
    Extract position samples from Chess960 PGN.

    Args:
        pgn_path: Path to PGN file
        output_path: Output JSONL path
        min_elo/max_elo: Rating range (1000-1600 = club players)
        skip_opening_plies: Skip first N moves (avoid opening theory)
        max_games: Limit for testing
    """
    samples = []
    games_processed = 0

    with open(pgn_path) as f:
        while (game := chess.pgn.read_game(f)):
            if games_processed >= max_games:
                break

            # Filter by rating
            try:
                white_elo = int(game.headers.get("WhiteElo", 0))
                black_elo = int(game.headers.get("BlackElo", 0))
                avg_elo = (white_elo + black_elo) / 2

                if not (min_elo <= avg_elo <= max_elo):
                    continue
            except:
                continue

            # Check it's Chess960
            if game.headers.get("Variant") != "Chess960":
                continue

            # Extract positions
            board = game.board()
            moves = list(game.mainline_moves())
            history = []

            for ply, move in enumerate(moves, 1):
                # Skip opening (avoid theory)
                if ply <= skip_opening_plies:
                    board.push(move)
                    history.append(move.uci())
                    continue

                # Create sample
                sample = {
                    "fen": board.fen(),
                    "history": history[-8:],  # Last 8 moves for context
                    "next_move": move.uci(),
                    "elo": int(avg_elo),
                    "result": game.headers.get("Result", "*"),
                    "ply": ply,
                }

                samples.append(sample)

                # Update board state
                board.push(move)
                history.append(move.uci())

            games_processed += 1

            if games_processed % 100 == 0:
                print(f"Processed {games_processed} games, {len(samples)} positions")

    # Save to JSONL
    print(f"\nWriting {len(samples)} positions to {output_path}")
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

    print(f"\nDataset statistics:")
    print(f"  Total positions: {len(samples):,}")
    print(f"  From games: {games_processed:,}")
    print(f"  Avg positions/game: {len(samples)/games_processed:.1f}")

    return samples

# Run extraction
extract_positions(
    pgn_path="data/chess/lichess_db_chess960_rated_2023-05.pgn",
    output_path="data/chess/chess960_positions.jsonl",
    min_elo=1000,
    max_elo=1600,  # Club players
    skip_opening_plies=8,
    max_games=10000  # Start with 10k games (~500k positions)
)
```

**Expected output:**
- 10,000 games → ~500,000 positions
- File size: ~100-150MB
- Time: 30-60 minutes

**Step 1.2: Create training format**

Transform to instruction format:

```python
def format_for_training(input_file, output_file):
    """Convert positions to instruction format for LLM."""

    with open(input_file) as f_in, open(output_file, 'w') as f_out:
        for line in tqdm(f_in):
            sample = json.loads(line)

            # Create instruction-following format
            instruction = f"""You are a chess player rated {sample['elo']} ELO playing Chess960.

Current position (FEN): {sample['fen']}
Recent moves: {' '.join(sample['history'])}

What is your next move? Respond with only the UCI move."""

            response = sample['next_move']

            # Llama 3 chat format
            text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}<|eot_id|>"""

            f_out.write(json.dumps({"text": text}) + '\n')

format_for_training(
    "data/chess/chess960_positions.jsonl",
    "data/chess/chess960_train.jsonl"
)
```

**Step 1.3: Train/validation split**

```python
import random

def split_dataset(input_file, train_file, val_file, val_ratio=0.05):
    with open(input_file) as f:
        lines = f.readlines()

    random.shuffle(lines)
    split_idx = int(len(lines) * (1 - val_ratio))

    with open(train_file, 'w') as f:
        f.writelines(lines[:split_idx])

    with open(val_file, 'w') as f:
        f.writelines(lines[split_idx:])

    print(f"Train: {split_idx:,} samples")
    print(f"Val: {len(lines) - split_idx:,} samples")

split_dataset(
    "data/chess/chess960_train.jsonl",
    "data/chess/train.jsonl",
    "data/chess/val.jsonl"
)
```

---

### Phase 2: Model Fine-Tuning (2-4 hours training time)

**Step 2.1: Configure QLoRA**

Create `finetune_chess_llama.py`:

```python
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# Configuration
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
OUTPUT_DIR = "out-chess960-llama3"
DATASET_PATH = "data/chess/train.jsonl"

# 4-bit quantization config (fits in 16GB)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,  # Double quantization for memory
)

# Load model
print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

# Prepare for k-bit training
model = prepare_model_for_kbit_training(model)

# LoRA configuration
lora_config = LoraConfig(
    r=32,  # Rank
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Load dataset
dataset = load_dataset("json", data_files={
    "train": "data/chess/train.jsonl",
    "validation": "data/chess/val.jsonl"
})

# Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,  # 2 epochs max to avoid overfitting
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=32,  # Effective batch = 32
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.02,
    weight_decay=0.01,
    bf16=True,
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=500,
    save_steps=1000,
    save_total_limit=3,
    load_best_model_at_end=True,
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
    gradient_checkpointing=True,  # Save memory
    max_grad_norm=1.0,
    report_to="none",  # Set to "wandb" if you want tracking
)

# Initialize trainer
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    args=training_args,
    max_seq_length=1024,  # Positions don't need long context
    packing=False,  # Don't pack multiple samples
    dataset_text_field="text",
)

# Train
print("\n" + "="*70)
print("Starting fine-tuning...")
print("="*70)
trainer.train()

# Save
print("\nSaving model...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\n✓ Training complete! Model saved to {OUTPUT_DIR}")
```

**Expected performance:**
- Training time: 2-4 hours on RTX 5060
- Memory usage: ~14GB GPU, ~8GB RAM
- Steps: ~15k-30k (depending on dataset size)

**Step 2.2: Monitor training**

Watch for:
- ✅ Loss decreasing to ~0.5-1.0 (validation)
- ✅ No large train/val gap (overfitting)
- ⚠️ If loss plateaus above 2.0: increase epochs or data
- ⚠️ If OOM: reduce `per_device_train_batch_size` or `max_seq_length`

---

### Phase 3: Inference & Testing (30 minutes)

**Step 3.1: Create chess engine interface**

Create `play_chess.py`:

```python
import chess
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

class ChessPlayer:
    def __init__(self, model_path, base_model="meta-llama/Llama-3.2-3B-Instruct"):
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)

        # Load base model
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        # Load LoRA weights
        self.model = PeftModel.from_pretrained(base, model_path)
        self.model.eval()

        print("Model loaded!")

    def get_move(self, board, elo=1200, temperature=1.2):
        """Get next move from model."""

        # Get recent move history
        moves = [m.uci() for m in board.move_stack[-8:]]
        history = ' '.join(moves) if moves else "None"

        # Create prompt
        prompt = f"""You are a chess player rated {elo} ELO playing Chess960.

Current position (FEN): {board.fen()}
Recent moves: {history}

What is your next move? Respond with only the UCI move."""

        # Format for Llama 3
        text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=20,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                        skip_special_tokens=True)

        # Extract UCI move (first 4-5 characters)
        move_str = response.strip().split()[0][:5]

        try:
            move = chess.Move.from_uci(move_str)
            if move in board.legal_moves:
                return move
        except:
            pass

        # Fallback: random legal move
        print(f"Invalid move '{move_str}', choosing random")
        import random
        return random.choice(list(board.legal_moves))

def play_game(player, starting_fen=None):
    """Play a Chess960 game."""

    if starting_fen:
        board = chess.Board(starting_fen)
    else:
        board = chess.Board()

    print(board)
    print()

    while not board.is_game_over():
        # Get model's move
        move = player.get_move(board, elo=1200, temperature=1.3)

        print(f"Move {board.fullmove_number}: {move.uci()}")
        board.push(move)
        print(board)
        print()

        if board.is_game_over():
            break

    print(f"Game over: {board.result()}")
    print(f"Reason: {board.outcome().termination.name if board.outcome() else 'Unknown'}")

# Usage
if __name__ == "__main__":
    player = ChessPlayer("out-chess960-llama3")

    # Test position
    play_game(player)
```

**Step 3.2: Evaluation script**

Create `evaluate_chess.py`:

```python
import chess
import chess.engine
from play_chess import ChessPlayer
import json

def evaluate_vs_stockfish(player, num_games=10, stockfish_depth=5):
    """
    Play against weak Stockfish to measure strength.
    """
    results = {"wins": 0, "losses": 0, "draws": 0}

    engine = chess.engine.SimpleEngine.popen_uci("/usr/bin/stockfish")  # Adjust path

    for game_num in range(num_games):
        board = chess.Board()

        while not board.is_game_over():
            if board.turn == chess.WHITE:
                # Model plays white
                move = player.get_move(board)
            else:
                # Stockfish plays black (weak)
                result = engine.play(board, chess.engine.Limit(depth=stockfish_depth))
                move = result.move

            board.push(move)

        # Record result
        outcome = board.outcome()
        if outcome.winner == chess.WHITE:
            results["wins"] += 1
        elif outcome.winner == chess.BLACK:
            results["losses"] += 1
        else:
            results["draws"] += 1

        print(f"Game {game_num+1}: {board.result()}")

    engine.quit()

    print(f"\nResults: {results}")
    print(f"Win rate: {results['wins']/num_games*100:.1f}%")

    return results

# Run evaluation
player = ChessPlayer("out-chess960-llama3")
evaluate_vs_stockfish(player, num_games=20)
```

---

### Phase 4: Refinement & Human-Like Tuning (Optional, 1-2 hours)

**Step 4.1: Add blunder mechanism**

Modify `get_move()` to occasionally make human-like mistakes:

```python
def get_move_with_blunders(self, board, elo=1200, blunder_rate=0.1):
    """
    Get move with human-like blunders.

    Args:
        blunder_rate: Probability of making a sub-optimal move
    """
    import random

    # Get legal moves
    legal_moves = list(board.legal_moves)

    # Occasionally pick a random legal move (blunder)
    if random.random() < blunder_rate:
        print("(Blundering...)")
        return random.choice(legal_moves)

    # Otherwise use model prediction
    return self.get_move(board, elo, temperature=1.3)
```

**Step 4.2: ELO conditioning test**

Test if ELO tokens affect play:

```python
# Test different skill levels
for elo in [800, 1200, 1600]:
    print(f"\nTesting ELO {elo}")
    move = player.get_move(board, elo=elo)
    print(f"Move: {move}")
```

---

## Timeline & Resource Estimates

| Phase | Task | Time | GPU Usage |
|-------|------|------|-----------|
| 0 | Setup | 30 min | 0% |
| 1 | Data prep | 2-3 hours | 0% |
| 2 | Fine-tuning | 2-4 hours | ~90% |
| 3 | Testing | 30 min | ~50% |
| 4 | Refinement | 1-2 hours | ~50% |
| **Total** | **End-to-end** | **6-10 hours** | - |

## Expected Results

**After Phase 2 (initial training):**
- ✅ Model generates legal UCI moves ~80-90% of the time
- ✅ Plays coherent Chess960 games
- ⚠️ May be too strong or too weak initially
- ⚠️ Might not exhibit human-like errors yet

**After Phase 4 (with tuning):**
- ✅ Plays at target ELO (1200-1600)
- ✅ Makes believable mistakes
- ✅ No opening book dependence (Chess960 trained)
- ✅ Can explain moves (with extended prompting)

## Success Metrics

1. **Legal move rate:** >95% (should be near-perfect after training)
2. **ELO estimate:** 1200-1600 when tested against Stockfish depth 5-8
3. **Blunder rate:** 10-20% (human-like, not random)
4. **Chess960 competence:** Doesn't collapse in non-standard positions

## Troubleshooting

### Out of Memory (OOM)

**Solution 1:** Reduce batch size
```python
per_device_train_batch_size=1
gradient_accumulation_steps=64  # Keep effective batch size
```

**Solution 2:** Reduce sequence length
```python
max_seq_length=512  # Down from 1024
```

**Solution 3:** Use gradient checkpointing
```python
gradient_checkpointing=True  # Already enabled
```

### Model outputs invalid moves

**Causes:**
- Not enough training data
- Temperature too high
- Model hasn't learned UCI format

**Solutions:**
- Add more examples (increase `max_games`)
- Lower temperature to 0.8-1.0
- Add validation during training (check move format)

### Model too strong/weak

**Too strong:**
- Use lower-rated games (800-1200 ELO)
- Increase blunder rate at inference
- Add noise during training

**Too weak:**
- Use higher-rated games (1400-1800 ELO)
- Reduce temperature
- Train longer

### Training too slow

**Solutions:**
- Reduce dataset size (start with 5k games)
- Use TinyLlama 1.1B instead (2x faster)
- Reduce `max_seq_length` to 512

## Next Steps After MVP

1. **Add move explanations:**
   - Train to output: `{move} because {reason}`
   - Example: `e2e4 because controlling the center`

2. **Multi-task learning:**
   - Predict move + evaluation + best line
   - More human-like decision making

3. **Synthetic data augmentation:**
   - Use Stockfish with noise for more positions
   - Mix 20% synthetic, 80% human

4. **Web interface:**
   - Build simple Flask/Gradio app
   - Play against the bot in browser

5. **Benchmark suite:**
   - Create test positions (tactics, endgames)
   - Measure human-like error distribution

## File Structure

```
nanogpt/stories/
├── data/
│   └── chess/
│       ├── lichess_db_chess960_rated_2023-05.pgn  # ✓ Already have
│       ├── chess960_positions.jsonl               # Generated Phase 1
│       ├── train.jsonl                            # Generated Phase 1
│       └── val.jsonl                              # Generated Phase 1
├── docs/
│   ├── chess-readme.md                            # ✓ Already have
│   └── chess-implementation-plan.md               # This file
├── scripts/
│   ├── prepare_chess_data.py                      # Phase 1
│   ├── finetune_chess_llama.py                    # Phase 2
│   ├── play_chess.py                              # Phase 3
│   └── evaluate_chess.py                          # Phase 3
└── out-chess960-llama3/                           # Model output
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── ...
```

## Summary

**Recommended approach:**
1. Start with **Llama 3.2 3B** + 4-bit QLoRA
2. Train on **10k games** (~500k positions) from 1000-1600 ELO
3. Fine-tune for **2 epochs** (~3 hours)
4. Test and iterate

**Why this works:**
- ✅ Fits your hardware (16GB GPU)
- ✅ Fast iteration (hours, not days)
- ✅ Proven architecture (Llama 3.2 is excellent for instructions)
- ✅ Large dataset available (700MB PGN)
- ✅ Chess960 prevents opening book memorization

**Key insight from your Watson experiments:**
Just like TinyLlama (1.1B) beat your 85M custom model due to better pretraining, Llama 3.2 (3B) will understand chess concepts faster than training from scratch because it already knows language structure, logic, and has seen some chess notation during pretraining.

Ready to start? I can help you set up any of these phases!
