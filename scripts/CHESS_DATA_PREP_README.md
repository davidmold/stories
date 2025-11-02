# Chess960 Data Preparation Guide

## Quick Start

### Step 1: Install Dependencies

```bash
# Install python-chess library
pip install python-chess

# Verify setup
python scripts/test_chess_setup.py
```

**Expected output:**
- ✓ python-chess installed
- ✓ PGN file found (~700 MB)
- ✓ Sample game read successfully
- Dataset size estimates

### Step 2: Prepare Training Data

```bash
# Run data preparation (default: 10,000 games)
python scripts/prepare_chess_data.py

# This will create:
#   data/chess/chess960_positions.jsonl  (~raw positions)
#   data/chess/chess960_formatted.jsonl  (~formatted for training)
#   data/chess/train.jsonl               (~95% of data)
#   data/chess/val.jsonl                 (~5% of data)
```

**Expected time:** 30-60 minutes
**Expected output:** ~500,000 training positions from 10,000 games

### Step 3: Verify Output

```bash
# Check file sizes
ls -lh data/chess/*.jsonl

# Preview training sample
head -1 data/chess/train.jsonl | python -m json.tool
```

---

## Configuration Options

### Basic Usage

```bash
# Use defaults (10k games, ELO 1000-1600)
python scripts/prepare_chess_data.py
```

### Custom Configuration

```bash
# More games (slower, more data)
python scripts/prepare_chess_data.py --max-games 20000

# Different skill level (stronger players)
python scripts/prepare_chess_data.py --min-elo 1400 --max-elo 1800

# Weaker players (more mistakes to learn from)
python scripts/prepare_chess_data.py --min-elo 800 --max-elo 1200

# Process ALL games (will take hours!)
python scripts/prepare_chess_data.py --max-games 999999

# Different model format
python scripts/prepare_chess_data.py --format tinyllama
```

### All Options

```
--pgn              Path to PGN file (default: data/chess/lichess_db_chess960_rated_2023-05.pgn)
--output-dir       Output directory (default: data/chess)
--min-elo          Minimum ELO (default: 1000)
--max-elo          Maximum ELO (default: 1600)
--max-games        Max games to process (default: 10000)
--skip-opening     Skip first N plies (default: 8)
--format           Output format: llama3 or tinyllama (default: llama3)
```

---

## Output Format

### Raw Positions (chess960_positions.jsonl)

```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
  "history": ["e2e4"],
  "next_move": "e7e5",
  "elo": 1250,
  "result": "1-0",
  "ply": 2,
  "white_elo": 1245,
  "black_elo": 1255
}
```

### Formatted for Training (train.jsonl)

```json
{
  "text": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nYou are a chess player rated 1250 ELO playing Chess960.\n\nCurrent position (FEN): rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1\nRecent moves: e2e4\n\nWhat is your next move? Respond with only the UCI move.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\ne7e5<|eot_id|>",
  "elo": 1250,
  "ply": 2
}
```

---

## Dataset Statistics

### Expected Sizes (10,000 games)

| File | Size | Samples | Description |
|------|------|---------|-------------|
| positions.jsonl | ~100 MB | ~500k | Raw position data |
| formatted.jsonl | ~200 MB | ~500k | Training format |
| train.jsonl | ~190 MB | ~475k | Training split (95%) |
| val.jsonl | ~10 MB | ~25k | Validation split (5%) |

### Position Distribution

- **Opening phase (plies 1-8):** Skipped (avoid memorization)
- **Middle game (plies 9-30):** ~60% of positions
- **Late game (plies 31+):** ~40% of positions

### ELO Distribution (1000-1600 range)

- Beginner (1000-1200): ~25%
- Intermediate (1200-1400): ~50%
- Advanced club (1400-1600): ~25%

---

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'chess'"

**Solution:**
```bash
pip install python-chess
```

### Error: "FileNotFoundError: data/chess/lichess_db_chess960_rated_2023-05.pgn"

**Solution:** Check the file exists:
```bash
ls -lh data/chess/*.pgn
```

If missing, specify correct path:
```bash
python scripts/prepare_chess_data.py --pgn /path/to/your/file.pgn
```

### Processing is very slow

**Causes:**
- Large PGN file
- Processing all games

**Solutions:**
- Reduce `--max-games` (start with 5000)
- Use faster disk (SSD vs HDD)
- Expected speed: ~100-200 games/second

### Not enough training data

**Solutions:**
- Increase `--max-games` to 20000 or 50000
- Widen ELO range: `--min-elo 800 --max-elo 1800`
- Download more PGN files from Lichess

### Too much data (out of disk space)

**Solutions:**
- Reduce `--max-games`
- Process in batches
- Delete intermediate files:
  ```bash
  rm data/chess/chess960_positions.jsonl
  rm data/chess/chess960_formatted.jsonl
  # Keep only train.jsonl and val.jsonl
  ```

---

## Understanding the Data

### What is FEN?

**Forsyth-Edwards Notation** - represents a chess position:

```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

- Board state (rank by rank)
- Active player (w/b)
- Castling rights (KQkq)
- En passant square
- Halfmove clock
- Fullmove number

### What is UCI?

**Universal Chess Interface** - move notation:

```
e2e4    # Pawn from e2 to e4
e7e5    # Pawn from e7 to e5
g1f3    # Knight from g1 to f3
b8c6    # Knight from b8 to c6
e1g1    # Castling (king side)
```

### Why Chess960?

**Fischer Random Chess** prevents:
- Opening book memorization
- Rote learning of theory
- Engines playing first 20 moves perfectly

**Forces:**
- Understanding over memorization
- Thinking from move 1
- Human-like evaluation

---

## Next Steps

Once data preparation is complete:

### 1. Verify data quality

```bash
# Count samples
wc -l data/chess/train.jsonl
wc -l data/chess/val.jsonl

# Check file sizes
du -h data/chess/*.jsonl

# Preview samples
head -3 data/chess/train.jsonl | python -m json.tool
```

### 2. Proceed to fine-tuning

```bash
# Create the fine-tuning script (see implementation plan)
python scripts/finetune_chess_llama.py
```

### 3. Expected training

- **Model:** Llama 3.2 3B with QLoRA
- **Time:** 2-4 hours
- **Memory:** ~14GB GPU
- **Epochs:** 2
- **Output:** Playable chess bot!

---

## Advanced: Processing Full Dataset

To use the entire 700MB PGN file:

```bash
# This will take 2-4 hours and produce millions of positions
python scripts/prepare_chess_data.py --max-games 999999

# Expected output:
#   ~3-5 million positions
#   ~1-2 GB training data
#   Much longer training time (8-12 hours)
```

**Recommendation:** Start with 10k games, test the model, then scale up if needed.

---

## Data Quality Checks

After preparation, verify quality:

```python
import json

# Check ELO distribution
elos = []
with open('data/chess/train.jsonl') as f:
    for line in f:
        sample = json.loads(line)
        elos.append(sample['elo'])

import statistics
print(f"Mean ELO: {statistics.mean(elos):.0f}")
print(f"Median ELO: {statistics.median(elos):.0f}")
print(f"Min ELO: {min(elos)}")
print(f"Max ELO: {max(elos)}")

# Should see:
#   Mean ELO: ~1300
#   Median ELO: ~1300
#   Min ELO: 1000
#   Max ELO: 1600
```

---

## Tips for Best Results

### ELO Range Selection

| Range | Skill Level | Behavior |
|-------|-------------|----------|
| 800-1200 | Beginner | Frequent blunders, tactical mistakes |
| 1000-1600 | Club player | Occasional mistakes, decent strategy |
| 1400-1800 | Strong club | Rare mistakes, good positional play |
| 1800+ | Advanced | Very few mistakes, deep calculation |

**Recommendation:** Use 1000-1600 for believable human-like play.

### Skip Opening Plies

- `--skip-opening 8`: Skip first 8 moves (default)
- `--skip-opening 4`: Include some opening (riskier)
- `--skip-opening 12`: Focus on middle/endgame

**Recommendation:** 8 plies (4 moves per side) is a good balance.

### Dataset Size

| Games | Positions | Training Time | Quality |
|-------|-----------|---------------|---------|
| 5,000 | ~250k | 1-2 hours | Good for testing |
| 10,000 | ~500k | 2-4 hours | Recommended start |
| 20,000 | ~1M | 4-8 hours | Better quality |
| 50,000+ | ~2.5M+ | 12+ hours | Diminishing returns |

**Recommendation:** Start with 10k, scale up if model quality isn't sufficient.

---

## Summary

**What you're creating:**
- Human Chess960 game positions
- Filtered by skill level (club players)
- Formatted for LLM training
- Ready for QLoRA fine-tuning

**What the model will learn:**
- Valid chess moves
- Human-like mistakes
- Position evaluation
- No opening book dependency

**Time investment:**
- Setup: 5 minutes
- Data prep: 30-60 minutes
- Verification: 5 minutes
- **Total: ~1 hour**

Ready to start? Run:
```bash
python scripts/test_chess_setup.py
```
