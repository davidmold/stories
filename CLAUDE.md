# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **optimized** GPT language model training project that trains a 40M parameter model on 8 classic public domain books (~4.5MB, 805K words) with a two-stage pipeline: pretraining on raw text, then fine-tuning on Q&A pairs. Built on nanoGPT architecture with modern optimizations.

## Model Architecture (Optimized)

**40M Parameter GPT Model with Modern Optimizations:**
- 8 transformer layers (`n_layer = 8`)
- 8 query heads, 4 key-value heads (`n_head = 8, n_kv_head = 4`) - **Grouped Query Attention (GQA)**
- 512 embedding dimension (`n_embd = 512`)
- 256 token context window for pretraining (`block_size = 256`)
- 128 token context window for Q&A fine-tuning (`block_size = 128`)
- **RMSNorm** instead of LayerNorm (10-15% faster)
- **No bias** in linear layers (better performance)
- **PyTorch 2.0 compilation** enabled (20-30% speedup)

**Performance improvements over baseline:**
- 30% faster training (2.5-3 hours vs 3-4 hours for 15k iterations)
- 25% less memory (8-10GB vs 11-13GB)
- Can use larger batch size (96 vs 64)

The model is defined in [model.py](model.py) with support for:
- Flash Attention 2 (automatic in PyTorch 2.9)
- Grouped Query Attention (GQA) for memory efficiency
- RMSNorm (faster than LayerNorm)
- Optional: RoPE, SwiGLU, gradient checkpointing
- Fused AdamW optimizer (automatic)

## Training Pipeline (3 Stages)

### Stage 1: Pretrain on Books
```bash
python train.py config/train_stories.py
```
- Trains on 8 classic books from `data/public_domain_stories/`
- Duration: ~2.5-3 hours on 16GB GPU (15,000 iterations)
- Learning rate: 6e-4 with cosine decay
- Batch size: 96 (effective 192 with gradient accumulation)
- Saves to: `out-stories-40m/ckpt.pt`
- Expected final loss: ~2.5-3.0
- **First run:** Compilation takes 1-2 minutes, then speeds up

### Stage 2: Prepare Q&A Dataset
```bash
python prepare_qa_dataset.py
```
- Creates Q&A pairs from handcrafted questions in the script
- Duration: ~1 minute
- Outputs to: `data/qa_finetune/` (train.bin, val.bin, meta.pkl)
- Uses same tokenizer vocabulary as pretraining

### Stage 3: Fine-tune on Q&A
```bash
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa
python train.py config/finetune_qa.py
```
- Loads pretrained weights, starts fresh optimizer
- Duration: ~10-15 minutes (1,000 iterations)
- Learning rate: 1e-4 (much lower than pretraining)
- Saves to: `out-stories-qa/ckpt.pt`
- **IMPORTANT:** Must set `init_from = 'resume'` in config/finetune_qa.py after running finetune_from_pretrained.py

## Common Commands

### Full Automated Pipeline
```bash
./run_full_pipeline.sh
```
Runs all 3 stages automatically and generates test reports (~3-4 hours total with optimizations).

### Testing
```bash
# Test pretrained model (before Q&A fine-tuning)
python test_comprehension.py out-stories-40m/ckpt.pt

# Test fine-tuned model
python test_comprehension.py out-stories-qa/ckpt.pt
```

Expected results:
- Pretrained only: ~30-40% accuracy (knows content but not Q&A format)
- After fine-tuning: ~60-80% accuracy (knows both)

### Sampling/Generation
```bash
# Generate Q&A responses
python sample.py --out_dir=out-stories-qa --start="Q: Who is Alice?" --num_samples=3

# Generate story continuations
python sample.py --out_dir=out-stories-40m --start="Once upon a time" --max_new_tokens=500
```

## Configuration System

Uses a Python-based config system via [configurator.py](configurator.py). Config files override defaults by executing as Python code.

**Key config files:**
- [config/train_stories.py](config/train_stories.py) - Stage 1 pretraining (optimized 40M model)
- [config/finetune_qa.py](config/finetune_qa.py) - Stage 3 Q&A fine-tuning

**Critical optimization settings (already configured):**
```python
# In config/train_stories.py and config/finetune_qa.py:
use_rms_norm = True       # RMSNorm (faster than LayerNorm)
n_kv_head = 4             # Grouped Query Attention (saves memory)
bias = False              # No bias (better performance)
compile = True            # PyTorch 2.0 compilation (faster)
batch_size = 96           # Larger batch thanks to GQA
```

**Common adjustments:**

For out-of-memory errors (should not happen on 16GB GPU):
```python
batch_size = 64  # reduce from 96
gradient_accumulation_steps = 3  # increase to maintain effective batch size
```

To fit even larger model (60M params):
```python
n_layer = 10
n_head = 10
n_embd = 640
n_kv_head = 4  # Keep GQA
batch_size = 64
```

## Data Format

Training data uses binary token files:
- `train.bin` - NumPy array of uint16 token IDs
- `val.bin` - NumPy array of uint16 token IDs
- `meta.pkl` - Pickle file with vocabulary mapping

The 8 books are located in `data/public_domain_stories/` and have already been tokenized.

## Key Implementation Details

### Modern Optimizations Enabled

1. **Flash Attention 2** - Automatically used in PyTorch 2.9 (2-4x faster attention, 20% less memory)
2. **Grouped Query Attention (GQA)** - 4 KV heads instead of 8 (20-30% memory savings)
3. **RMSNorm** - Simpler normalization used in LLaMA, Mistral (10-15% faster)
4. **PyTorch Compilation** - JIT compilation for optimized execution (20-30% speedup after initial compile)
5. **Fused AdamW** - CUDA-optimized optimizer (automatic, 5-10% faster)
6. **No bias** - Better performance and slightly fewer parameters

### Fine-tuning Process
1. `finetune_from_pretrained.py` loads pretrained checkpoint and creates fresh checkpoint with model weights but no optimizer state
2. Must manually update `config/finetune_qa.py` to set `init_from = 'resume'` (or use sed in run_full_pipeline.sh)
3. Training script loads model weights and initializes fresh optimizer
4. **CRITICAL:** Fine-tuning config must use same architecture settings as pretraining (`use_rms_norm=True`, `n_kv_head=4`, `bias=False`)

### Q&A Dataset Generation
- Handcrafted Q&A pairs defined in [prepare_qa_dataset.py](prepare_qa_dataset.py)
- To add more questions, edit the `qa_pairs` dictionary in that file
- Questions cover: characters, events, properties, objects/locations
- Format: `"Q: <question>"` followed by `"A: <answer>"`

### Distributed Training
The training script ([train.py](train.py)) supports DDP (DistributedDataParallel):
```bash
# Single GPU
python train.py config/train_stories.py

# Multi-GPU on single node
torchrun --standalone --nproc_per_node=4 train.py config/train_stories.py
```

### Checkpoint Format
Checkpoints are PyTorch .pt files containing:
- `model` - Model state dict
- `model_args` - GPTConfig parameters (includes optimization settings)
- `optimizer` - Optimizer state (not in fresh fine-tune checkpoints)
- `iter_num` - Current iteration
- `best_val_loss` - Best validation loss seen
- `config` - Training configuration

## Hardware Requirements

**Current optimized configuration (16GB GPU):**
- GPU: 16GB NVIDIA GPU (tested on RTX series)
- Memory usage: 8-10GB (leaves headroom for system/drivers)
- Time: ~2.5-3 hours for full pretraining (15k iterations)
- Can scale up to 60M params (12-14GB) or 85M params (15-16GB with gradient checkpointing)

**Minimum:**
- GPU: 8GB VRAM
- Reduce batch_size to 64 or enable gradient checkpointing

## Expected Training Behavior

- Loss should decrease steadily during pretraining
- **First run:** PyTorch compilation takes 1-2 minutes, then training accelerates significantly
- Subsequent runs are fast immediately
- Gradient accumulation allows larger effective batch sizes
- Memory usage: ~8-10GB on 16GB GPU (plenty of headroom)
- Checkpoints saved at every eval_interval

## Adding More Books

1. Add .txt files to `data/public_domain_stories/`
2. Run the prepare.py script in that directory to regenerate train.bin/val.bin
3. Retrain from scratch with `python train.py config/train_stories.py`

## Advanced Configuration Options

The model supports additional optimizations (not currently enabled):

**Rotary Position Embeddings (RoPE):**
```python
use_rope = True  # Better extrapolation to longer sequences
```
Note: Incompatible with existing checkpoints

**SwiGLU Activation:**
```python
use_swiglu = True  # Better quality but increases params to ~60M
```

**Gradient Checkpointing:**
```python
gradient_checkpointing = True  # For fitting 85M+ params (saves 30% memory, costs 20% speed)
```

## Troubleshooting

**Out of Memory:**
- Should not happen with current config on 16GB GPU
- If it does: reduce `batch_size` to 64 or 48
- Or enable `gradient_checkpointing = True`

**Slow first run:**
- Expected: PyTorch compilation takes 1-2 minutes on first run
- Subsequent iterations are much faster

**Model quality issues:**
- Ensure fine-tuning uses same architecture as pretraining
- Check that `use_rms_norm`, `n_kv_head`, and `bias` match between configs
