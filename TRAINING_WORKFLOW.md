# Chess LLM Training Workflow

## Quick Summary

**For standard chess training, use pre-tokenized datasets to save time:**

```bash
# Step 1: Prepare data from PGN (you run this)
python scripts/prepare_chess_data.py \
    --pgn data/chess/lichess_db_standard_rated_2014-04.pgn \
    --output-dir data/chess_standard_finetune \
    --skip-opening 0 \
    --max-games 100000

# Step 2: Pre-tokenize (run once, saves hours on restarts)
python scripts/preprocess_chess_dataset.py \
    --input-dir data/chess_standard_finetune \
    --output-dir data/chess_standard_finetune_processed

# Step 3: Train (modify script to use processed data)
python scripts/finetune_chess_standard.py
```

## Why Pre-tokenize?

**Without pre-tokenization:**
- Every training run tokenizes 100k+ samples
- Takes 5-10 minutes before first training step
- If training crashes, re-tokenize everything
- Total wasted time: 30-60 minutes across restarts

**With pre-tokenization:**
- Tokenize once, train many times
- Training starts immediately
- Disk space: ~100-200MB for tokenized data
- Time saved: Hours across multiple runs

## Detailed Steps

### 1. Prepare Raw Data

Extract positions from PGN files:

```bash
python scripts/prepare_chess_data.py \
    --pgn data/chess/lichess_db_standard_rated_2014-04.pgn \
    --output-dir data/chess_standard_finetune \
    --skip-opening 0 \
    --max-games 100000 \
    --min-elo 1000 \
    --max-elo 1600
```

This creates:
- `data/chess_standard_finetune/positions.jsonl` (raw positions)

Then format for training:

```bash
cd data/chess_standard_finetune
python ../../scripts/prepare_chess_data.py  # Uses default workflow
```

This creates:
- `data/chess_standard_finetune/train.jsonl`
- `data/chess_standard_finetune/val.jsonl`

### 2. Pre-tokenize (Optional but Recommended)

```bash
python scripts/preprocess_chess_dataset.py \
    --input-dir data/chess_standard_finetune \
    --output-dir data/chess_standard_finetune_processed \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --max-length 256
```

This creates Arrow format datasets:
- `data/chess_standard_finetune_processed/train/`
- `data/chess_standard_finetune_processed/val/`

### 3. Modify Training Script

If you pre-tokenized, update `scripts/finetune_chess_standard.py`:

**Change this:**
```python
from datasets import load_dataset

dataset = load_dataset("json", data_files={
    "train": TRAIN_DATA,
    "validation": VAL_DATA
})
```

**To this:**
```python
from datasets import load_from_disk

dataset = {
    "train": load_from_disk("data/chess_standard_finetune_processed/train"),
    "validation": load_from_disk("data/chess_standard_finetune_processed/val")
}
```

**And remove the formatting function** (data is already tokenized):
```python
# Remove this:
def formatting_func(example):
    return example["text"]

# And this:
formatting_func=formatting_func,

# Instead, just pass the dataset directly
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
    # No formatting_func needed!
)
```

### 4. Train

```bash
python scripts/finetune_chess_standard.py
```

## Comparison: Chess960 vs Standard Chess

### Chess960 Model (`out-chess960-llama3`)
- Training data: 442k positions from Chess960 games
- Skip opening: 8 plies
- Current ELO: ~770
- Issue: Scattered learning across 960 starting positions

### Standard Chess Model (`out-chess-standard-llama3`)
- Training data: 810k+ positions from standard chess games
- Skip opening: 0 plies (includes opening theory!)
- Expected ELO: 900-1100
- Benefit: Concentrated learning on one starting position

## After Training

Test both models:

```bash
# Test standard chess model
python scripts/rate_chess_model.py --model out-chess-standard-llama3 --games 5

# Test Chess960 model
python scripts/rate_chess_model.py --model out-chess960-llama3 --games 5

# Compare ELO ratings!
```

## Troubleshooting

**"Dataset already tokenized" warning:**
- This is fine if using pre-tokenized data
- The script detects `input_ids` field and skips re-tokenization

**Out of memory during preprocessing:**
- Reduce `batch_size` in the map() call (default: 1000)
- Process in smaller chunks

**Training crashes and restarts:**
- With pre-tokenized data: Just restart, it resumes from checkpoint
- Without pre-tokenized data: Re-tokenizes everything (wasted time)

This is why pre-tokenization is worth it for large datasets!
