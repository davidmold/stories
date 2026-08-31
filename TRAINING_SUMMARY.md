# Chess LLM Training Configurations

## Hardware Comparison

### Chess960 Model (Initial Training)
- **Hardware**: RTX 5060 Ti 16GB
- **Config**: `scripts/finetune_chess_llama.py`
- **Settings**:
  - Steps: 2,000 (initial) → 10,000 (extended)
  - Batch size: 8
  - Gradient accumulation: 2
  - Effective batch: 16
  - LoRA R: 8 → 32 (extended)
  - Learning rate: 2e-4 → 1e-4 (extended)
- **Time**: ~3.5s/step = 2 hours (2k steps) or 10 hours (10k steps)
- **Result**: ~770 ELO, 20% legal move rate

### Standard Chess Model (Current - Optimized!)
- **Hardware**: RTX 5060 Ti 16GB
- **Config**: `scripts/finetune_chess_standard.py` (optimized)
- **Settings**:
  - Steps: 3,000 (sweet spot between quality and time)
  - Batch size: 8
  - Gradient accumulation: 4
  - Effective batch: 32
  - LoRA R: 8 (proven to work well)
  - Learning rate: 1e-4
- **Time**: ~3.5s/step = **2-3 hours total**
- **Expected**: 900-1100 ELO (better data + opening theory)

## Why These Settings?

### Steps: 3,000 (not 10,000)
- Chess960 got decent results at 2,000 steps
- Standard chess has better data (all same starting position)
- 3,000 steps is a good middle ground
- Saves 7 hours vs 10k steps!

### Batch Size: 8 (not 16)
- RTX 5060 Ti has 16GB VRAM (not 40GB like A100)
- Batch size 16 causes OOM or very slow CPU offloading
- Batch size 8 fits comfortably in memory
- Use gradient accumulation to compensate

### Gradient Accumulation: 4 (not 2)
- Effective batch size = 8 × 4 = 32
- Same as the A100 config (16 × 2 = 32)
- No quality loss, just accumulates gradients longer
- Slightly slower but avoids OOM

### LoRA R: 8 (not 32)
- R=32 has 4× more trainable parameters than R=8
- R=32 is 4× slower to train
- R=8 worked fine for Chess960 model
- Diminishing returns above R=16 for this task

### Learning Rate: 1e-4 (not 2e-4)
- Lower LR for more stable fine-tuning
- Prevents catastrophic forgetting
- Works well with longer training (3k steps)

## Memory Usage Breakdown

### RTX 5060 Ti 16GB with Current Settings:
```
Model (4-bit quantized):        ~2.5 GB
LoRA adapters (R=8):           ~0.3 GB
Optimizer states:              ~0.5 GB
Activations (batch=8):         ~4-5 GB
Gradient accumulation:         ~2 GB
System overhead:               ~1 GB
-------------------------------------------
Total:                         ~10-11 GB
Free memory:                   ~5-6 GB (headroom)
```

### What Would Break:
- **Batch size 16**: ~14-15 GB → OOM or CPU offload (60s/step)
- **LoRA R=32**: +1 GB → Still fits but slower
- **Gradient checkpointing OFF**: Current config (preferred for speed)

## Training Speed Estimates

### RTX 5060 Ti 16GB:
- First 10 steps: 30-60s/step (PyTorch compilation + cache warmup)
- After warmup: **~3.5s/step** (confirmed from Chess960 training)
- Total time: 3,000 steps × 3.5s = 10,500s = **2.9 hours**

### A100 40GB (for comparison):
- After warmup: ~1.5-2s/step
- Total time: 3,000 steps × 2s = 6,000s = **1.7 hours**

## Data Comparison

### Chess960 Dataset:
- Games: 442,000 positions
- Starting positions: 960 (scattered learning)
- Skip opening: 8 plies
- Result: Model never learned "good first moves"

### Standard Chess Dataset:
- Games: 810,000+ positions (1.8× more data)
- Starting position: 1 (concentrated learning)
- Skip opening: **0 plies** (includes opening theory!)
- Expected: Model learns e4/d4 are good, won't play f6 on move 1

## Expected Improvements

Based on the data and optimization changes:

| Metric | Chess960 | Standard (Expected) |
|--------|----------|---------------------|
| ELO | 770 | 900-1100 |
| Legal move rate | ~20% | 40-60% |
| Game length | 10-15 moves | 20-30 moves |
| Opening quality | Terrible (f6??) | Decent (e4/d4) |
| Training time | 2-10 hours | **2-3 hours** |

## Optimization Checklist

✅ **Reduced steps** from 10k to 3k (3.3× faster)
✅ **Kept batch size** at 8 (fits in 16GB)
✅ **Increased gradient accumulation** to maintain effective batch
✅ **Kept LoRA R=8** (4× faster than R=32)
✅ **Disabled gradient checkpointing** (20% faster)
✅ **More frequent checkpoints** (250 steps vs 500)
✅ **Include opening moves** (skip-opening 0)
✅ **Larger dataset** (810k vs 442k positions)

## Running the Training

```bash
# 1. Prepare data (you're running this now)
python scripts/prepare_chess_data.py \
    --pgn data/chess/lichess_db_standard_rated_2014-04.pgn \
    --output-dir data/chess_standard_finetune \
    --skip-opening 0 \
    --max-games 100000

# 2. Optional: Pre-tokenize (saves time on restarts)
python scripts/preprocess_chess_dataset.py \
    --input-dir data/chess_standard_finetune \
    --output-dir data/chess_standard_finetune_processed

# 3. Train! (2-3 hours on RTX 5060 Ti)
python scripts/finetune_chess_standard.py
```

## Monitoring Training

Watch for these signs:

✅ **Good signs:**
- Training loss decreasing steadily
- Eval loss tracking train loss (not diverging)
- Steps taking ~3.5s after first 10 steps
- GPU memory ~10-11 GB

⚠️ **Bad signs:**
- Steps taking >10s (CPU offload, reduce batch size)
- OOM errors (reduce batch size to 6 or enable gradient checkpointing)
- Eval loss increasing (overfitting, but unlikely at 3k steps)
- GPU memory >15 GB (about to OOM)

## After Training

Compare the two models:

```bash
# Rate standard chess model
python scripts/rate_chess_model.py --model out-chess-standard-llama3 --games 10

# Rate Chess960 model
python scripts/rate_chess_model.py --model out-chess960-llama3 --games 10

# Compare ELO ratings!
```

Expected outcome: Standard chess model should be 100-300 ELO stronger due to better training data and opening theory.
