# Chess LLM Project - Current Status & Testing Guide

## Quick Context
Training Llama 3.2 3B to play chess at 800-1000 ELO. Goal: Prove a small LLM can learn basic chess strategy (most LLMs can't).

## Two Models Exist

### Chess960 Model
- **Path**: `out-chess960-llama3/`
- **Data**: 442k Chess960 positions, skipped first 8 moves
- **Performance**: ~770 ELO, plays terribly (f6 opening, dies by move 12)
- **Problem**: Scattered learning across 960 starting positions, never learned openings

### Standard Chess Model
- **Path**: `out-chess-standard-llama3/`
- **Data**: 810k standard chess positions, includes ALL moves (even openings!)
- **Status**: Training now (3000 steps, ~2.7 hours, 3.25s/step)
- **Expected**: 900-1100 ELO, better openings, longer games

## TESTING PROTOCOL (Run These After Training)

### 1. Test vs Random (CRITICAL - Proves Learning!)
```bash
python scripts/test_vs_random.py --model out-chess960-llama3 --games 20
python scripts/test_vs_random.py --model out-chess-standard-llama3 --games 20
```

**Interpretation**:
- < 40% wins: Model is random (FAILED)
- 60-80% wins: Learned strategy (SUCCESS)

### 2. ELO Rating vs Stockfish
```bash
python scripts/rate_chess_model.py --model out-chess960-llama3 --games 10
python scripts/rate_chess_model.py --model out-chess-standard-llama3 --games 10
```

### 3. Head-to-Head (TODO - Need to Create)
Have the two models play each other to see which training approach works better.

## Key Implementation Details

### Hybrid Move Selection (scripts/play_chess.py)
1. Generate 10 diverse candidates
2. If all illegal: score legal moves by log probability, sample with temperature

**User's insight**: "Constrain choices and use probabilities instead of fighting against them"

### Training Config (RTX 5060 Ti 16GB)
- Batch size: 6 (not 8 - OOM at 8)
- Gradient accum: 5 (effective batch = 30)
- LoRA R: 8 (fast enough, good quality)
- Steps: 3000 (2.7 hours)
- **Eval disabled**: Takes 4+ hours with SFTTrainer (bug)

## Files You Need

**Testing**:
- `scripts/test_vs_random.py` - vs random baseline
- `scripts/rate_chess_model.py` - vs Stockfish
- `scripts/play_chess.py` - interactive play

**Training**:
- `scripts/finetune_chess_standard.py` - standard chess (running)
- `scripts/finetune_chess_llama.py` - Chess960 (done)

**Data**:
- `data/chess_standard_finetune/train.jsonl` - 422k training samples
- `data/chess_standard_finetune/val.jsonl` - 30k validation samples

## Expected Results

| Test | Chess960 | Standard Chess |
|------|----------|----------------|
| vs Random | < 60%? | 60-80% |
| ELO | 770 | 900-1100 |
| Opening quality | Terrible | Good |
| Game length | 12 moves | 20-30 moves |

**Hypothesis**: Standard chess (one starting position + opening theory) beats Chess960 (960 positions, no openings).
