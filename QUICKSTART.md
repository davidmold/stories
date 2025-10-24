# Quick Start Guide

## Goal
Train a 40M parameter GPT model on 8 classic books and fine-tune it to answer questions about them.

## Prerequisites
- GPU with CUDA (recommended) or CPU (very slow)
- Python 3.8+
- ~8GB GPU memory (or reduce model size)

## Option 1: Automated Pipeline (Recommended)

Run everything automatically (~4-5 hours total):

```bash
cd ../stories
source venv/bin/activate  # Or: venv/Scripts/activate on Windows
./run_full_pipeline.sh
```

This runs:
1. Pretrain on 8 books (~3-4 hours)
2. Prepare Q&A dataset (~1 minute)
3. Fine-tune on Q&A (~10-15 minutes)
4. Test comprehension on both models

**Results** saved to:
- `results_pretrained.txt` - Before fine-tuning
- `results_finetuned.txt` - After fine-tuning

## Option 2: Manual Steps

### Step 1: Setup (5 minutes)

```bash
cd ../stories
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Pretrain on Books (~3-4 hours on GPU)

```bash
python train.py config/train_stories.py
```

**What this does:**
- Trains 40M parameter model on 8 classic books
- Saves checkpoint to `out-stories-40m/ckpt.pt`
- Takes ~15,000 iterations

**Monitor:**
- Loss should decrease to ~2.5-3.0
- Progress logged every 10 iterations

### Step 3: Prepare Q&A Dataset (~1 minute)

```bash
python prepare_qa_dataset.py
```

**What this does:**
- Creates Q&A pairs about all 8 books
- Saves to `data/qa_finetune/`
- Uses same vocabulary as training data

### Step 4: Fine-tune on Q&A (~10-15 minutes)

```bash
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa
sed -i "s/init_from = 'scratch'/init_from = 'resume'/" config/finetune_qa.py
python train.py config/finetune_qa.py
```

**What this does:**
- Loads pretrained weights
- Trains on Q&A format
- Saves to `out-stories-qa/ckpt.pt`

### Step 5: Test Comprehension

```bash
# Test pretrained model
python test_comprehension.py out-stories-40m/ckpt.pt

# Test fine-tuned model
python test_comprehension.py out-stories-qa/ckpt.pt
```

**Example output:**
```
ALICE IN WONDERLAND
✓ Q: Who is Alice?
   A: Alice is a young girl who falls down a rabbit hole...
✓ Q: What is the Cheshire Cat?
   A: The Cheshire Cat is a cat that can disappear...

Alice in Wonderland: 6/7 = 85.7%
OVERALL: 24/32 = 75.0%
```

## Generating Samples

```bash
# Ask a question
python sample.py --out_dir=out-stories-qa --start="Q: Who is Sherlock Holmes?"

# Generate story continuation
python sample.py --out_dir=out-stories-40m --start="Alice wondered if" --num_samples=3
```

## Troubleshooting

### "CUDA out of memory"

Reduce batch size in `config/train_stories.py`:

```python
batch_size = 32  # Reduce from 64
gradient_accumulation_steps = 4  # Increase to maintain effective batch
```

Or use smaller model:

```python
n_layer = 6      # 12M params instead of 40M
n_head = 6
n_embd = 384
```

### Training is very slow

1. Make sure you're using GPU:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   # Should print: True
   ```

2. Enable compilation (if PyTorch 2.0+):
   ```python
   # In config/train_stories.py:
   compile = True
   ```

### Fine-tuning doesn't improve results

Make sure you:
1. Loaded pretrained weights correctly
2. Used much lower learning rate (1e-4 vs 6e-4)
3. Changed `init_from = 'resume'` in config

## Expected Results

| Model | Accuracy | Why |
|-------|----------|-----|
| Pretrained only | ~30-40% | Knows content but not Q&A format |
| Fine-tuned | ~60-80% | Knows both content and Q&A format |

**Comparison to your Alice-only model:**
- Your Alice model: 12M params, 1 book → 14% accuracy
- This model: 40M params, 8 books → 60-80% accuracy
- **~5x improvement!**

## Next Steps

1. **Add more Q&A pairs**: Edit `prepare_qa_dataset.py`
2. **Train longer**: Increase `max_iters` in configs
3. **Scale up**: Use larger model (see README.md)
4. **Add more books**: Download from Project Gutenberg

## Files Overview

```
stories/
├── README.md              ← Full documentation
├── QUICKSTART.md          ← This file
├── run_full_pipeline.sh   ← Automated pipeline
├── config/
│   ├── train_stories.py   ← Stage 1: Pretrain
│   └── finetune_qa.py     ← Stage 3: Fine-tune
├── prepare_qa_dataset.py  ← Stage 2: Generate Q&A
├── test_comprehension.py  ← Testing script
└── data/public_domain_stories/ ← Dataset
```

## Time Estimate

| Stage | GPU | CPU |
|-------|-----|-----|
| Pretrain (15k iters) | 3-4 hours | Days |
| Q&A prep | 1 min | 1 min |
| Fine-tune (1k iters) | 10-15 min | Hours |
| **Total** | **~4-5 hours** | **Not recommended** |

---

**Ready?** Run: `./run_full_pipeline.sh`
