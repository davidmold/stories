"""
Training configuration for OpenWebText Subset - OPTIMIZED 48M MODEL
===================================================================

This trains an optimized ~48M parameter model on a 200MB subset of OpenWebText.

Dataset:
- ~200MB of web text (10% of full OpenWebText)
- ~100M tokens (doubled from original 50M tokens)
- GPT-2 BPE tokenization (50257 vocab size)

OPTIMIZATIONS ENABLED:
- Grouped Query Attention (GQA): 3 KV heads instead of 6 (20-30% less memory)
- RMSNorm: Faster normalization than LayerNorm (10-15% speedup)
- PyTorch Compilation: 20-30% faster training after initial compilation
- No bias in linear layers: Slightly better performance
- Larger batch size possible thanks to memory savings

TRAINING STRATEGY:
- 10,000 iterations for 200MB dataset (doubled from 5,000)
- Can train longer without memorization concerns
- Standard dropout and learning rate (less overfitting risk)

Expected training time: ~6-8 hours on 16GB GPU
Expected final loss: ~3.2-3.8 (web text is more diverse than books)
"""

# Output configuration
out_dir = 'out-openwebtext-48m'
eval_interval = 500  # Evaluate every 500 iterations
eval_iters = 200
log_interval = 10

# Model will be initialized from scratch
always_save_checkpoint = True
init_from = 'scratch'

# Data
dataset = 'openwebtext'
gradient_accumulation_steps = 2  # Effective batch = 96 * 2 = 192
batch_size = 96  # Increased from 64 thanks to memory optimizations
block_size = 256  # Context window

# Model - OPTIMIZED ~48M parameters (adjusted for vocab size)
n_layer = 6  # Reduced to 6 layers to get closer to 40M range
n_head = 6  # 6 heads for clean division with n_embd=384
n_embd = 384  # 384 is divisible by 6 (64 per head)
dropout = 0.2  # Standard dropout (less overfitting risk with 54M tokens)
bias = False  # No bias in linear layers (slightly better performance)

# MODERN OPTIMIZATIONS
use_rms_norm = True  # Use RMSNorm instead of LayerNorm (10-15% faster)
use_rope = False  # Keep learned embeddings for compatibility
use_swiglu = False  # Keep GELU to maintain ~48M params
gradient_checkpointing = False  # Not needed for 48M model on 16GB GPU
n_kv_head = 3  # Grouped Query Attention - 3 KV heads (half of n_head=6)

# Optimizer
learning_rate = 6e-4  # Standard GPT learning rate
max_iters = 10000  # Increased for 200MB dataset (doubled from 5000)
lr_decay_iters = 10000  # Match max_iters
min_lr = 6e-5  # 10% of learning_rate
beta2 = 0.99
warmup_iters = 1000  # Increased warmup for larger dataset
weight_decay = 0.1  # Standard weight decay for regularization

# System
device = 'cuda'
compile = True  # PyTorch 2.0 compilation for 20-30% speedup (first run is slow)
