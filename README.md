# Stories Project - Large-Scale Public Domain Literature Training

This project trains a **40M parameter GPT model** on 8 classic public domain books (~805K words, 4.5MB) and fine-tunes it to answer questions about the content.

## Dataset

**8 Classic Books:**
- Alice in Wonderland (147KB)
- Pride and Prejudice (726KB)
- Sherlock Holmes Adventures (574KB)
- The Picture of Dorian Gray (436KB)
- Moby Dick (1.2MB)
- Frankenstein (412KB)
- A Tale of Two Cities (769KB)
- Aesop's Fables (247KB)

**Total:** ~805,000 words of classic literature

## Model Architecture

**Scaled-up from your previous 12M model:**

| Parameter | Previous (12M) | New (40M) | Reason |
|-----------|----------------|-----------|---------|
| Layers | 6 | 8 | More depth for complex patterns |
| Heads | 6 | 8 | Better attention capacity |
| Embedding | 384 | 512 | Richer representations |
| Block size | 128 | 256 | Longer context for comprehension |
| **Total params** | **~12M** | **~40M** | **3.3x larger** |

## Setup

1. **Create virtual environment:**
```bash
cd ../stories
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. **Verify dataset:**
```bash
ls -lh data/public_domain_stories/
# Should see: train.bin, val.bin, meta.pkl, and all .txt files
```

## Training Pipeline

### Stage 1: Pretrain on Full Dataset

Train the model on all 8 books to learn language patterns and story content.

```bash
python train.py config/train_stories.py
```

**Expected training time:**
- GPU (CUDA): ~3-4 hours (15,000 iterations)
- CPU: Not recommended (very slow for 40M model)

**Monitor progress:**
- Training loss should decrease to ~2.5-3.0
- Validation loss should track training loss
- Checkpoints saved to `out-stories-40m/ckpt.pt`

### Stage 2: Prepare Q&A Dataset

Generate Q&A pairs for fine-tuning (questions about all 8 books).

```bash
python prepare_qa_dataset.py
```

**Output:**
- `data/qa_finetune/train.bin` - Q&A training data
- `data/qa_finetune/val.bin` - Q&A validation data
- `data/qa_finetune/meta.pkl` - Shared vocabulary

**Q&A Examples:**
- "Q: Who is Alice?" → "A: Alice is a young girl who falls down a rabbit hole..."
- "Q: What is Moby Dick?" → "A: Moby Dick is a giant white whale..."
- "Q: Who is Sherlock Holmes?" → "A: Sherlock Holmes is a famous detective..."

### Stage 3: Fine-tune on Q&A

Load the pretrained model and fine-tune on Q&A pairs.

```bash
# First, prepare the checkpoint for fine-tuning
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa

# Then fine-tune
python train.py config/finetune_qa.py
```

**Expected training time:**
- GPU: ~10-15 minutes (1000 iterations)

**Why this works:**
- Model already learned story content from Stage 1
- Fine-tuning teaches it the Q&A format
- Lower learning rate (1e-4) prevents forgetting

## Testing

### Test Comprehension Across All Books

```bash
# Test pretrained model (before fine-tuning)
python test_comprehension.py out-stories-40m/ckpt.pt

# Test fine-tuned model
python test_comprehension.py out-stories-qa/ckpt.pt
```

**Test categories:**
- Character recognition (Who is X?)
- Story events (Does X happen?)
- Character properties (Is X a person?)
- Objects and locations (What is X?)

### Generate Sample Text

```bash
# Sample from pretrained model
python sample.py --out_dir=out-stories-40m --start="Q: Who is Alice?" --num_samples=3

# Sample from fine-tuned model
python sample.py --out_dir=out-stories-qa --start="Q: Who is Sherlock Holmes?" --num_samples=3
```

## Configuration Files

### [config/train_stories.py](config/train_stories.py)
- **Purpose:** Pretrain 40M model on all 8 books
- **Output:** `out-stories-40m/`
- **Iterations:** 15,000 (~3-4 hours on GPU)
- **Key params:**
  - `n_layer=8, n_head=8, n_embd=512` (40M parameters)
  - `block_size=256` (longer context)
  - `learning_rate=6e-4`

### [config/finetune_qa.py](config/finetune_qa.py)
- **Purpose:** Fine-tune on Q&A format
- **Output:** `out-stories-qa/`
- **Iterations:** 1,000 (~10-15 minutes)
- **Key params:**
  - Same architecture as pretrain
  - `learning_rate=1e-4` (much lower)
  - `block_size=128` (shorter for Q&A)

## Results Comparison

| Model | Parameters | Dataset | Expected Comprehension |
|-------|-----------|---------|----------------------|
| Previous (Alice only) | 12M | 147KB | ~14% (as shown in ALICE_COMPREHENSION.md) |
| Stories Pretrained | 40M | 4.5MB | ~30-40% (knows content, not Q&A format) |
| Stories Fine-tuned | 40M | 4.5MB + Q&A | ~60-80% (knows both content and format) |

## Troubleshooting

### Out of Memory

If you get CUDA OOM errors:

```python
# Edit config/train_stories.py:
batch_size = 32  # Reduce from 64
gradient_accumulation_steps = 4  # Increase from 2 to maintain effective batch size
```

Or use a smaller model:

```python
n_layer = 6  # Reduce from 8
n_head = 6   # Reduce from 8
n_embd = 384 # Reduce from 512
# This gives ~12M parameters (your previous size)
```

### Training is Slow

```python
compile = True  # Enable PyTorch 2.0 compilation (if supported)
```

Note: First compilation takes ~1 minute, then training accelerates.

### Fine-tuning Doesn't Work

Make sure to load pretrained weights:

```bash
# This copies model weights and resets optimizer
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa

# Then update config/finetune_qa.py to use 'resume' instead of 'scratch'
# Change: init_from = 'scratch'
# To: init_from = 'resume'
```

## Project Structure

```
stories/
├── config/
│   ├── train_stories.py      # Stage 1: Pretrain on 8 books
│   └── finetune_qa.py         # Stage 3: Fine-tune on Q&A
├── data/
│   ├── public_domain_stories/ # Training data (from nanoGPT)
│   │   ├── train.bin
│   │   ├── val.bin
│   │   └── meta.pkl
│   └── qa_finetune/           # Q&A data (generated)
│       ├── train.bin
│       ├── val.bin
│       └── meta.pkl
├── out-stories-40m/           # Pretrained model checkpoints
├── out-stories-qa/            # Fine-tuned model checkpoints
├── model.py                   # GPT model definition
├── train.py                   # Training script
├── sample.py                  # Sampling/generation script
├── prepare_qa_dataset.py      # Stage 2: Generate Q&A data
├── finetune_from_pretrained.py # Helper for loading weights
├── test_comprehension.py      # Testing script
└── README.md                  # This file
```

## Next Steps

### Expand Q&A Dataset

Edit [prepare_qa_dataset.py](prepare_qa_dataset.py) to add more questions:

```python
qa_pairs = {
    "Alice in Wonderland": [
        ("Q: Your new question?", "A: Your answer."),
        # Add more...
    ],
}
```

Then regenerate:
```bash
python prepare_qa_dataset.py
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa
python train.py config/finetune_qa.py
```

### Scale Up Further

For even better results (requires more GPU memory):

```python
# Edit config/train_stories.py:
n_layer = 12      # GPT-2 small has 12 layers
n_head = 12
n_embd = 768
# This gives ~117M parameters (GPT-2 small size)
```

### Train Longer

```python
# Edit config/train_stories.py:
max_iters = 30000  # Double training time
lr_decay_iters = 30000
```

## Comparison to Your Previous Work

| Aspect | Previous (nanoGPT) | This (stories) |
|--------|-------------------|----------------|
| Dataset | Alice only (147KB) | 8 books (4.5MB) |
| Model size | 12M parameters | 40M parameters |
| Context | 128 tokens | 256 tokens |
| Books covered | 1 | 8 |
| Training time | ~30 min | ~4 hours |
| Expected accuracy | ~14% | ~60-80% |

The larger model and dataset should give significantly better comprehension!


## To Chat with a model

Use 
```
python chat.py out-stories-40m/ckpt.pt
```

or
```
python chat.py out-watson/ckpt.pt
```

## To Fine Tune on Watson Data

How to Run It (Once OpenWebText Training Finishes)
Step 1: Prepare the checkpoint
# Copy your trained OpenWebText model to start fine-tuning
python finetune_from_pretrained.py out-openwebtext-48m/ckpt.pt out-watson
Step 2: Fine-tune on Watson conversations
python train.py config/finetune_watson.py
This will:
Take ~5-10 minutes (only 300 iterations)
Teach the model to speak as Dr. Watson
Save to out-watson/ckpt.pt

## To Train the 85M model
🚀 Quick Start
# Step 1: Pretrain on OpenWebText (~1.5-2 hours)
python train.py config/train_openwebtext_85m.py

# Step 2: Prepare fine-tuning checkpoint
python finetune_from_pretrained.py out-openwebtext-85m/ckpt.pt out-watson-85m

# Step 3: Fine-tune on Watson (~10 minutes)
python train.py config/finetune_watson_85m.py

# Step 4: Test the improved Watson
python chat.py out-watson-85m/ckpt.pt

## To fine tune tinyllama on watson
🚀 Quick Start
To fine-tune TinyLlama on Watson:
# Install missing dependency (if needed)
pip install accelerate

# Run fine-tuning (~10-15 minutes)
python finetune_tinyllama_watson.py

# Chat with fine-tuned model
python chat_huggingface.py out-tinyllama-watson