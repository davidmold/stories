"""
Fine-tune Watson conversational model from pretrained OpenWebText model.

Starting from the model trained on OpenWebText,
we now teach it to BE Watson in conversation.

This assumes you're fine-tuning from out-openwebtext-48m/ckpt.pt
"""

# Output
out_dir = 'out-watson'
eval_interval = 50  # Evaluate more frequently to catch overfitting
eval_iters = 20  # Fewer eval iterations since dataset is small
log_interval = 10
always_save_checkpoint = True

# Start from your pretrained model
init_from = 'resume'
# Make sure this points to your book-trained checkpoint
# You'll need to copy it or point to the right directory

# Data - your generated Watson conversations
dataset = 'watson_finetune'
gradient_accumulation_steps = 1  # No gradient accumulation needed for small dataset
batch_size = 16  # Smaller batch to reduce overfitting
block_size = 256

# Model - MUST MATCH OpenWebText model (48M parameters)
n_layer = 6  # CHANGED to match OpenWebText model
n_head = 6  # CHANGED to match OpenWebText model
n_embd = 384  # CHANGED to match OpenWebText model
dropout = 0.1  # INCREASED from 0.2 for better regularization
bias = False  # No bias in linear layers (slightly better performance)

# Modern optimizations (MUST match pretrained model)
use_rms_norm = True
use_rope = False
use_swiglu = False
gradient_checkpointing = False
n_kv_head = 3  # CHANGED to match OpenWebText model (half of n_head=6)

# Fine-tuning optimizer settings (gentler than pretraining)
learning_rate = 5e-5  # Much lower to prevent overfitting
max_iters = 300  # Just a few hundred iterations to avoid overfitting
lr_decay_iters = 300
min_lr = 1e-5
beta2 = 0.99
warmup_iters = 20  # Shorter warmup for fewer iterations

# Early stopping (in case it starts overfitting)
early_stopping = True
early_stopping_patience = 5
early_stopping_min_delta = 0.01

# System
device = 'cuda'
compile = True
