# 85M Parameter Model Training Guide

## Overview

This guide covers training the larger 85M parameter model on OpenWebText and fine-tuning it for Watson conversations. The 85M model should provide **25-35% better coherence** compared to the 48M model.

## Model Specifications

### Architecture Comparison

| Metric | 48M Model | 85M Model | Change |
|--------|-----------|-----------|--------|
| Layers | 6 | 8 | +33% |
| Heads | 6 | 8 | +33% |
| Embedding Dim | 384 | 512 | +33% |
| KV Heads (GQA) | 3 | 4 | +33% |
| **Total Params** | **~48M** | **~85M** | **+77%** |
| Memory Usage | 8-10GB | 12-14GB | +40% |
| Training Time | 1 hour | 1.5-2 hours | +50-100% |

### Expected Performance

**Loss Improvements:**
- 48M final loss: ~4.0-4.2
- 85M final loss: ~3.0-3.4 (expected)
- **Improvement: ~25% lower loss**

**Quality Improvements:**
- Better long-range coherence
- Less topic drift
- Fewer contradictions
- More consistent character voice (for Watson)
- Approaching "fluent" quality

## Training Pipeline

### Stage 1: Pretrain on OpenWebText (200MB)

**Command:**
```bash
cd /home/davidmold/projects/nanogpt/stories
source venv/bin/activate
python train.py config/train_openwebtext_85m.py
```

**What to expect:**
- Duration: ~1.5-2 hours (8,000 iterations)
- Memory: ~12-14GB GPU (fits 16GB comfortably)
- Final train loss: ~3.0-3.2
- Final val loss: ~3.2-3.4
- Output: `out-openwebtext-85m/ckpt.pt`

**Training behavior:**
- First run: Compilation takes 1-2 minutes
- Loss should drop faster than 48M model
- Reaches lower final loss due to more capacity
- Val/train gap should stay small (~0.1-0.2)

### Stage 2: Prepare Fine-tuning Checkpoint

**Command:**
```bash
python finetune_from_pretrained.py out-openwebtext-85m/ckpt.pt out-watson-85m
```

**What this does:**
- Loads pretrained weights from OpenWebText training
- Creates fresh checkpoint with no optimizer state
- Prepares for fine-tuning with clean optimizer

### Stage 3: Fine-tune on Watson Conversations

**Command:**
```bash
python train.py config/finetune_watson_85m.py
```

**What to expect:**
- Duration: ~10-15 minutes (300 iterations)
- Much faster than 48M due to better capacity
- Final loss: ~2.5-3.0 (better than 48M's ~3.5)
- Output: `out-watson-85m/ckpt.pt`

## Testing the Model

### Generate Watson Conversations

```bash
# Chat interactively with Watson
python chat.py out-watson-85m/ckpt.pt

# Generate sample responses
python sample.py --out_dir=out-watson-85m --start="H: Tell me about Holmes" --num_samples=3
```

### Compare with 48M Model

**Side-by-side comparison:**
```bash
# Test 48M Watson
python chat.py out-watson/ckpt.pt

# Test 85M Watson
python chat.py out-watson-85m/ckpt.pt
```

**What to look for:**
- **Coherence**: Does 85M maintain topic better across turns?
- **Consistency**: Does 85M contradict itself less?
- **Character**: Does 85M stay in Watson's voice more reliably?
- **Fracturing**: Is 85M less "fractured" in responses?

## Expected Quality Difference

### 48M Watson (Current)
- ✅ Captures Victorian voice
- ✅ Stays somewhat on topic
- ⚠️ Occasionally loses thread
- ⚠️ Sometimes contradicts self
- ⚠️ Feels "fractured"

### 85M Watson (Expected)
- ✅ Captures Victorian voice (same)
- ✅ Stays reliably on topic
- ✅ Maintains thread across multi-turn conversations
- ✅ Rarely contradicts self
- ✅ Feels more "coherent" and "intelligent"
- ✅ Better context tracking

## Configuration Files

### Pretraining Config
**File:** [config/train_openwebtext_85m.py](config/train_openwebtext_85m.py)

**Key settings:**
- `n_layer = 8`, `n_head = 8`, `n_embd = 512`
- `n_kv_head = 4` (GQA for memory efficiency)
- `batch_size = 64` (reduced to fit larger model)
- `gradient_accumulation_steps = 3` (keeps effective batch at 192)
- `max_iters = 8000` (fewer than 48M - larger model learns faster)

### Fine-tuning Config
**File:** [config/finetune_watson_85m.py](config/finetune_watson_85m.py)

**Key settings:**
- Same architecture as pretraining (MUST match!)
- `learning_rate = 5e-5` (low to prevent catastrophic forgetting)
- `max_iters = 300` (quick specialization)
- `dropout = 0.1` (regularization for small dataset)

## Memory Management

### GPU Memory Usage

**Breakdown for 85M model:**
- Model weights: ~4GB
- Optimizer state: ~4GB
- Activations: ~3-5GB
- **Total: ~12-14GB**

**If you run out of memory:**

Option 1 - Reduce batch size:
```python
batch_size = 48  # down from 64
gradient_accumulation_steps = 4  # up from 3 (keeps effective batch at 192)
```

Option 2 - Enable gradient checkpointing:
```python
gradient_checkpointing = True  # Saves 30% memory, costs 20% speed
```

Option 3 - Reduce context window:
```python
block_size = 128  # down from 256 (only if desperate)
```

## Troubleshooting

### Training Loss Not Improving
- **Check:** Is learning rate too low?
- **Fix:** Try `learning_rate = 8e-4` instead of 6e-4

### Validation Loss Increasing
- **Issue:** Overfitting
- **Fix:** Increase dropout to 0.3, reduce max_iters

### Out of Memory Error
- **Fix:** See "Memory Management" section above
- Start with reducing batch_size to 48

### Watson Fine-tuning Loses Coherence
- **Issue:** Learning rate too high or too many iterations
- **Fix:** Reduce to `learning_rate = 3e-5` or `max_iters = 200`

## Scaling Laws Context

### Why 85M Parameters?

Based on research, model quality scales as:
- **10x parameters → ~2.5x quality improvement**
- **2x parameters → ~1.4x quality improvement**

For your case:
- 48M → 85M is ~1.77x parameters
- Expected: ~25-35% quality improvement
- This is the "sweet spot" for 16GB GPU with 200MB data

### Data-to-Parameters Ratio

**Optimal ratio from research:** ~10 tokens per parameter

Your setup:
- 48M params + 100M tokens = 2.1 tokens/param (slightly data-starved)
- 85M params + 100M tokens = 1.2 tokens/param (more data-starved)

**Implication:** The 85M model could benefit from even more data (400MB+), but should still outperform 48M on current data due to better capacity.

## Next Experiments

Once you've trained the 85M model, you could explore:

### 1. More Data
Train 85M on 400MB OpenWebText:
- Change `SUBSET_FRACTION = 0.20` in `data/openwebtext/prepare.py`
- Increase `max_iters = 12000` in config
- Expected: Another 10-15% improvement

### 2. Even Larger Model (124M)
If 85M fits comfortably:
- `n_layer = 10`, `n_head = 10`, `n_embd = 640`, `n_kv_head = 5`
- Expected memory: ~15-16GB (very tight)
- Expected: Another 20-30% improvement over 85M

### 3. Fine-tune on Different Characters
Use the same pipeline for other characters:
- Prepare character-specific conversation dataset
- Fine-tune 85M base model
- Compare personality capture vs 48M

## Summary Commands

**Full pipeline (sequential):**
```bash
# 1. Pretrain on OpenWebText (1.5-2 hours)
python train.py config/train_openwebtext_85m.py

# 2. Prepare for fine-tuning (instant)
python finetune_from_pretrained.py out-openwebtext-85m/ckpt.pt out-watson-85m

# 3. Fine-tune on Watson (10 minutes)
python train.py config/finetune_watson_85m.py

# 4. Test Watson chatbot
python chat.py out-watson-85m/ckpt.pt
```

**Comparison test:**
```bash
# Side-by-side quality check
echo "Testing 48M Watson..."
python sample.py --out_dir=out-watson --start="H: What do you think of Holmes?" --num_samples=1

echo "Testing 85M Watson..."
python sample.py --out_dir=out-watson-85m --start="H: What do you think of Holmes?" --num_samples=1
```

## Expected Timeline

**Total time investment:**
- OpenWebText pretraining: 1.5-2 hours
- Watson fine-tuning: 10 minutes
- Testing and comparison: 15 minutes
- **Total: ~2-2.5 hours**

**Value proposition:**
- 77% more parameters
- 50-100% more training time
- 25-35% better quality
- Noticeable reduction in "fractured" responses
- Worth it for experimentation and learning

---

**Ready to start?** Run `python train.py config/train_openwebtext_85m.py` when you're ready to begin!
