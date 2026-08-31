# Running Chess Fine-tuning on Google Colab (A100)

This guide shows how to run the extended chess fine-tuning (10k steps, LoRA R=32) on Google Colab with an A100 GPU.

## Prerequisites

1. **Google Colab Pro or Pro+** (required for A100 access)
   - Colab Pro: $9.99/month, A100 not guaranteed
   - Colab Pro+: $49.99/month, priority A100 access
   - Free tier: Only T4 GPUs (too slow for this task)

2. **HuggingFace Account**
   - Create account at https://huggingface.co
   - Accept Meta Llama 3.2 license at https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
   - Create access token at https://huggingface.co/settings/tokens (read access)

3. **Your chess training data**
   - `data/chess/train.jsonl` (442,185 samples)
   - `data/chess/val.jsonl` (30,000 samples)

## Option 1: Upload Files to Colab (Recommended for first run)

### Step 1: Create a new Colab notebook

Go to https://colab.research.google.com and create a new notebook.

### Step 2: Change runtime to A100

1. Click **Runtime** → **Change runtime type**
2. Select **A100 GPU** (requires Colab Pro+)
3. Click **Save**

### Step 3: Upload your files

Run this in a Colab cell to create directory structure:

```python
# Create directory structure
!mkdir -p scripts data/chess config
```

Then upload these files using the file browser (left sidebar):
- `scripts/finetune_chess_llama.py` → `/content/scripts/`
- `data/chess/train.jsonl` → `/content/data/chess/`
- `data/chess/val.jsonl` → `/content/data/chess/`

**Note:** `train.jsonl` is ~100MB, upload may take 2-3 minutes.

### Step 4: Install dependencies

```python
!pip install -q transformers datasets peft trl accelerate bitsandbytes scipy
!pip install -q python-chess  # For the play scripts later
```

### Step 5: Authenticate with HuggingFace

```python
from huggingface_hub import login
login()  # Will prompt for your token
```

### Step 6: Run training

```python
# Navigate to directory
%cd /content

# Start training
!python scripts/finetune_chess_llama.py
```

**Expected duration:** ~3-4 hours on A100 (10,000 steps)

**Monitor progress:**
- Loss should decrease from ~2.0 to ~0.5-0.6
- Token accuracy should reach 75-80%+
- Eval loss printed every 500 steps

### Step 7: Download trained model

After training completes:

```python
# Compress the output directory
!tar -czf chess-model.tar.gz out-chess960-llama3-extended/

# Download via Colab file browser or copy to Google Drive
from google.colab import drive
drive.mount('/content/drive')
!cp chess-model.tar.gz /content/drive/MyDrive/
```

## Option 2: Use Google Drive (Better for repeated runs)

### Step 1: Upload data to Google Drive

1. Create folder: `My Drive/chess_training/`
2. Upload files:
   - `scripts/finetune_chess_llama.py`
   - `data/chess/train.jsonl`
   - `data/chess/val.jsonl`

### Step 2: Mount Drive in Colab

```python
from google.colab import drive
drive.mount('/content/drive')

# Create symlinks to your files
!ln -s /content/drive/MyDrive/chess_training/scripts /content/scripts
!ln -s /content/drive/MyDrive/chess_training/data /content/data

# Output will also save to Drive
!mkdir -p /content/drive/MyDrive/chess_training/models
```

### Step 3: Run training with Drive output

Modify the output directory to save directly to Drive:

```python
# Edit the script to output to Drive
!sed -i 's|OUTPUT_DIR = "out-chess960-llama3-extended"|OUTPUT_DIR = "/content/drive/MyDrive/chess_training/models/out-chess960-llama3-extended"|' scripts/finetune_chess_llama.py

# Run training
!python scripts/finetune_chess_llama.py
```

**Advantage:** Model saves to Drive in real-time, survives disconnections.

## Option 3: Clone from GitHub (if you push the code)

If you push your code to GitHub:

```python
# Clone your repository
!git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
%cd YOUR_REPO

# Install dependencies
!pip install -q transformers datasets peft trl accelerate bitsandbytes scipy python-chess

# Authenticate and run
from huggingface_hub import login
login()

!python scripts/finetune_chess_llama.py
```

## Monitoring Training Progress

### Check GPU utilization

```python
!nvidia-smi -l 5  # Updates every 5 seconds
```

Expected: ~35-40GB used on A100 (out of 40GB)

### Watch training logs

The script prints progress every 5 steps:
```
Step 100/10000 | Loss: 1.234 | Token acc: 65.4% | Entropy: 0.89 | 1.2s/step
```

### Evaluation checkpoints

Every 500 steps, you'll see:
```
Eval loss: 0.845
Best model saved to: out-chess960-llama3-extended/checkpoint-500
```

## Expected Results

After 10,000 steps with LoRA R=32:
- **Training loss:** ~0.5-0.6 (vs 0.8 with R=8)
- **Token accuracy:** 75-80%+ (vs 70% with R=8)
- **Legal move accuracy:** 80%+ (vs ~20% with R=8)
- **Entropy:** 0.5-0.7 (more confident predictions)

## Troubleshooting

### Out of Memory (OOM)

If you get OOM errors:

```python
# Reduce batch size in the script
# Edit line 93:
BATCH_SIZE = 8  # instead of 16
```

### Disconnection during training

Colab may disconnect after ~12 hours. To resume:

1. Remount Drive (if using Option 2)
2. Training will resume from last checkpoint automatically
3. Or use Colab Pro+ for better stability

### Slow first 50 steps

PyTorch compilation takes ~2 minutes. After that, speed increases to 1-1.5s/step.

## After Training: Test the Model

### Download the trained model files

You need these files from `out-chess960-llama3-extended/`:
- `adapter_config.json`
- `adapter_model.safetensors`
- `trainer_state.json` (optional, for metrics)

### Test locally

Transfer files to your WSL2 environment and run:

```bash
# Copy model files to your local directory
# Then test with play_chess.py
python scripts/play_chess.py --model out-chess960-llama3-extended --elo 1200
```

## Cost Estimate

- **Colab Pro+:** $49.99/month
- **Training time:** ~3-4 hours
- **Compute units:** ~20-25 units (Pro+ gets 500/month)

**Tip:** You can complete 15-20 training runs per month on Pro+.

## Batch Size Recommendations

| GPU | VRAM | Batch Size | Training Time |
|-----|------|------------|---------------|
| A100 40GB | 40GB | 16 (recommended) | ~3-4 hours |
| A100 80GB | 80GB | 32 | ~2-3 hours |
| RTX 5060 Ti | 16GB | 8 | ~10 hours |

For Colab, stick with **BATCH_SIZE=16** on A100 40GB.
