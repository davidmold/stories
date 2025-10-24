"""
Fine-tune Watson conversational model from pretrained OpenWebText 85M model.

Starting from the 85M parameter model trained on OpenWebText,
we now teach it to BE Watson in conversation.

This assumes you're fine-tuning from out-openwebtext-85m/ckpt.pt

EXPECTED IMPROVEMENT over 48M Watson:
- 25-35% better coherence in multi-turn conversations
- Less "fractured" responses
- Better context tracking across longer exchanges
- Fewer contradictions and topic drift
- More consistent character voice
"""

# Output
out_dir = 'out-watson-85m'
eval_interval = 50  # Evaluate more frequently to catch overfitting
eval_iters = 20  # Fewer eval iterations since dataset is small
log_interval = 10
always_save_checkpoint = True

# Start from your pretrained 85M model
init_from = 'resume'
# Make sure this points to your OpenWebText 85M checkpoint
# You'll need to copy it or point to the right directory

# Data - your generated Watson conversations
dataset = 'watson_finetune'
gradient_accumulation_steps = 1  # No gradient accumulation needed for small dataset
batch_size = 16  # Smaller batch to reduce overfitting
block_size = 256

# Model - MUST MATCH OpenWebText 85M model parameters
n_layer = 8  # MUST match OpenWebText 85M
n_head = 8   # MUST match OpenWebText 85M
n_embd = 512  # MUST match OpenWebText 85M
dropout = 0.1  # Slightly higher than pretraining for regularization
bias = False  # No bias in linear layers (match pretrained model)

# Modern optimizations (MUST match pretrained model)
use_rms_norm = True
use_rope = False
use_swiglu = False
gradient_checkpointing = False
n_kv_head = 4  # MUST match OpenWebText 85M (half of n_head=8)

# Fine-tuning optimizer settings (gentler than pretraining)
learning_rate = 5e-5  # Much lower to prevent catastrophic forgetting
max_iters = 300  # Just a few hundred iterations to avoid overfitting
lr_decay_iters = 300
min_lr = 1e-5
beta2 = 0.99
warmup_iters = 20  # Shorter warmup for fewer iterations
weight_decay = 0.1

# System
device = 'cuda'
compile = True
