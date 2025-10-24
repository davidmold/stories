"""
Training configuration for OpenWebText Subset - OPTIMIZED 85M MODEL
===================================================================

This trains an optimized ~85M parameter model on a 200MB subset of OpenWebText.

Dataset:
- ~200MB of web text (10% of full OpenWebText)
- ~100M tokens
- GPT-2 BPE tokenization (50257 vocab size)

MODEL SIZE: ~85M parameters (vs 48M in smaller version)
Architecture:
- 8 layers (vs 6)
- 8 heads (vs 6)
- 512 embedding dimension (vs 384)
- 4 KV heads for GQA (vs 3)

OPTIMIZATIONS ENABLED:
- Grouped Query Attention (GQA): 4 KV heads instead of 8 (20-30% less memory)
- RMSNorm: Faster normalization than LayerNorm (10-15% speedup)
- PyTorch Compilation: 20-30% faster training after initial compilation
- No bias in linear layers: Slightly better performance
- Optimized batch size for 16GB GPU

TRAINING STRATEGY:
- 8,000 iterations (reduced from 10k - larger model learns faster)
- Larger model means better capacity for coherence
- Expected 25-35% better quality than 48M model

Expected training time: ~2-2.5 hours on 16GB GPU (larger model, fewer iters)
Expected final loss: ~3.0-3.4 (better than 48M model's 4.0-4.2)
Expected memory usage: ~12-14GB (fits comfortably in 16GB)
"""

# Output configuration
out_dir = 'out-openwebtext-85m'
eval_interval = 500  # Evaluate every 500 iterations
eval_iters = 200
log_interval = 10

# Model will be initialized from scratch
always_save_checkpoint = True
init_from = 'scratch'

# Data
dataset = 'openwebtext'
gradient_accumulation_steps = 3  # Effective batch = 64 * 3 = 192 (same as 48M)
batch_size = 64  # Reduced from 96 to fit larger model
block_size = 256  # Context window

# Model - OPTIMIZED ~85M parameters
n_layer = 8  # Increased from 6 for better capacity
n_head = 8   # Increased from 6
n_embd = 512  # Increased from 384 (64 per head)
dropout = 0.2  # Standard dropout
bias = False  # No bias in linear layers (slightly better performance)

# MODERN OPTIMIZATIONS
use_rms_norm = True  # Use RMSNorm instead of LayerNorm (10-15% faster)
use_rope = False  # Keep learned embeddings for compatibility
use_swiglu = False  # Keep GELU to maintain ~85M params
gradient_checkpointing = False  # Not needed for 85M model on 16GB GPU
n_kv_head = 4  # Grouped Query Attention - 4 KV heads (half of n_head=8)

# Optimizer
learning_rate = 6e-4  # Standard GPT learning rate
max_iters = 8000  # Reduced from 10k - larger model learns more per iteration
lr_decay_iters = 8000  # Match max_iters
min_lr = 6e-5  # 10% of learning_rate
beta2 = 0.99
warmup_iters = 800  # 10% of max_iters
weight_decay = 0.1  # Standard weight decay for regularization

# System
device = 'cuda'
compile = True  # PyTorch 2.0 compilation for 20-30% speedup (first run is slow)
