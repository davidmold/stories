# Chess960 Training - Ready to Go!

## ✓ What You Have

All scripts are ready:

1. **[prepare_chess_data.py](prepare_chess_data.py)** - ✓ Data extraction (DONE)
2. **[finetune_chess_llama.py](finetune_chess_llama.py)** - ✓ Training script (READY)
3. **[play_chess.py](play_chess.py)** - ✓ Play against model (READY)

Data prepared:
- ✓ `data/chess/train.jsonl` - Training data
- ✓ `data/chess/val.jsonl` - Validation data

---

## 🚀 Next Step: Start Training

```bash
# Start training (2-4 hours)
python scripts/finetune_chess_llama.py
```

### What Will Happen

**Phase 1: Loading (5-10 minutes)**
- Downloads Llama 3.2 3B (~6GB, one-time only)
- Loads in 4-bit quantization
- Applies LoRA adapters
- Loads your training data

**Phase 2: Training (2-4 hours)**
- 2 epochs through ~475k positions
- Progress logged every 50 steps
- Automatic evaluation every 500 steps
- Best model automatically saved

**Phase 3: Completion**
- Saves to `out-chess960-llama3/`
- Ready to play!

### Expected Output

```
======================================================================
Chess960 Fine-Tuning - Setup
======================================================================

✓ Training data: 475,000 samples
✓ Validation data: 25,000 samples
✓ GPU: NVIDIA GeForce RTX 5060 (16.0 GB)

======================================================================
Loading Model: meta-llama/Llama-3.2-3B-Instruct
======================================================================
...
✓ Model loaded
  Total parameters: 3,213,184,000

======================================================================
Applying LoRA (Low-Rank Adaptation)
======================================================================
✓ LoRA applied
  Trainable params: 42,991,616 (1.34%)
  Total params: 3,213,184,000

======================================================================
Starting Training
======================================================================

Expected time: 2-4 hours on 16GB GPU

Step 50 | train_loss: 2.145 | lr: 0.0002
Step 100 | train_loss: 1.876 | lr: 0.00019
...
```

### Monitoring Training

Watch for:
- **Train loss:** Should decrease from ~2.5 to ~0.5-1.0
- **Eval loss:** Should track train loss closely (within 0.1-0.2)
- **GPU memory:** Should be ~14-15GB

**Good signs:**
- Loss steadily decreasing
- Small gap between train/eval loss
- No crashes or OOM errors

**Warning signs:**
- Loss not decreasing after 1000 steps → check data
- Eval loss >> train loss → overfitting
- OOM errors → see troubleshooting below

---

## After Training: Play Chess!

Once training completes:

### Interactive Play

```bash
# Play as white against the model
python scripts/play_chess.py

# Play as black
python scripts/play_chess.py --color black

# Adjust difficulty
python scripts/play_chess.py --elo 800   # Easier
python scripts/play_chess.py --elo 1600  # Harder
```

### Watch Model Play Itself

```bash
# Self-play game
python scripts/play_chess.py --self-play

# Longer game
python scripts/play_chess.py --self-play --max-moves 100
```

### Test Specific Positions

```bash
# Test a position
python scripts/play_chess.py --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
```

---

## Troubleshooting

### Out of Memory (OOM)

**Error:** `CUDA out of memory`

**Solution 1:** Reduce batch size
```python
# In finetune_chess_llama.py, change:
BATCH_SIZE = 1  # Already at minimum
GRADIENT_ACCUM_STEPS = 64  # Increase from 32
```

**Solution 2:** Reduce sequence length
```python
MAX_SEQ_LENGTH = 512  # Down from 1024
```

**Solution 3:** Close other applications
- Close browser, other GPU programs
- Check GPU usage: `nvidia-smi`

### Training Very Slow

**Cause:** CPU training (no GPU detected)

**Check:**
```python
python -c "import torch; print(torch.cuda.is_available())"
```

Should print `True`. If `False`:
- Install CUDA-enabled PyTorch
- Check NVIDIA drivers

### Model Download Fails

**Error:** Network timeout or 401 error

**Solutions:**
- Check internet connection
- Try again (HuggingFace can be slow)
- Accept Llama 3 license at: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct

### Invalid Moves After Training

**Causes:**
- Not enough training (stop too early)
- Data quality issues
- Temperature too high

**Solutions:**
- Train for full 2 epochs
- Lower temperature: `--temperature 0.8`
- Check data has varied positions

---

## Expected Results

After training you should see:

### Quality Metrics

- **Legal move rate:** 90-95%+ (model generates valid UCI moves)
- **Playing strength:** ~1200-1400 ELO (club player level)
- **Human-like mistakes:** Occasional blunders, not random
- **Chess960 competent:** No collapse in unusual positions

### Example Game

```
1. White (1200 ELO): e2e4
   Black (1200 ELO): e7e5
2. White: g1f3
   Black: b8c6
3. White: f1c4
   Black: g8f6
...
```

Model should:
- ✅ Play legal moves
- ✅ Make some mistakes (human-like)
- ✅ Not follow opening book (Chess960 trained)
- ✅ Occasionally blunder but not randomly

---

## Training Tips

### First Run

**Start with defaults:**
- 2 epochs
- ELO 1000-1600
- 10,000 games

**Then iterate based on results:**
- Model too weak? → Add higher ELO games
- Model too strong? → Use lower ELO games
- Poor quality? → Train longer or more data

### Adjusting Skill Level

After training, you can control difficulty at inference:

```bash
# Easier opponent
python scripts/play_chess.py --elo 800 --temperature 1.5

# Harder opponent
python scripts/play_chess.py --elo 1600 --temperature 0.9
```

### Improving Quality

If model quality isn't good enough:

**Option 1: More data**
```bash
python scripts/prepare_chess_data.py --max-games 20000
# Then retrain
```

**Option 2: More epochs**
```python
# In finetune_chess_llama.py:
NUM_EPOCHS = 3  # Up from 2
```

**Option 3: Different ELO range**
```bash
# Higher skilled players
python scripts/prepare_chess_data.py --min-elo 1400 --max-elo 1800
```

---

## Files After Training

```
out-chess960-llama3/
├── adapter_config.json           # LoRA configuration
├── adapter_model.safetensors    # Trained weights (~170MB)
├── special_tokens_map.json      # Tokenizer config
├── tokenizer_config.json        # Tokenizer config
├── tokenizer.json               # Tokenizer vocab
└── logs/                        # Training logs
    └── events.out.tfevents.*    # TensorBoard logs
```

**Total size:** ~200MB (just the adapter weights, not full 3B model)

---

## Advanced: View Training Logs

If you enabled wandb or tensorboard:

```bash
# TensorBoard
tensorboard --logdir out-chess960-llama3/logs

# Then open: http://localhost:6006
```

You can see:
- Loss curves
- Learning rate schedule
- Gradient norms
- GPU utilization

---

## What You're Building

**A chess AI that:**
- Plays like a human club player (~1200-1600 ELO)
- Makes believable mistakes (not random blunders)
- Works in Chess960 (no opening book memorization)
- Can be tuned for different skill levels
- Runs on consumer hardware (16GB GPU)

**Based on your Watson experiments, you know:**
- Fine-tuning works (15 min to get coherent Watson)
- Pre-trained models are powerful (TinyLlama >> your 85M)
- Domain data matters (human games → human-like play)

**This chess project applies those lessons:**
- ✓ Uses Llama 3.2 3B (strong base)
- ✓ Fine-tunes on human Chess960 games
- ✓ Fast iteration (~2-4 hours)
- ✓ Fits your hardware

---

## Ready to Start?

```bash
python scripts/finetune_chess_llama.py
```

**Then grab a coffee and come back in 2-4 hours!** ☕

The model will be ready to play chess when training completes.

Good luck! 🎯♟️
