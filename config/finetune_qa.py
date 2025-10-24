"""
Fine-tune Optimized Stories model on Q&A dataset
================================================

Takes the pretrained optimized 40M parameter model and fine-tunes it on
Q&A pairs about all 8 books.

IMPORTANT: Must use the SAME architecture settings as pretraining:
- use_rms_norm = True
- n_kv_head = 4 (GQA)
- bias = False

Usage:
  1. Train base model first: python train.py config/train_stories.py
  2. Prepare Q&A dataset: python prepare_qa_dataset.py
  3. Prepare checkpoint: python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa
  4. Fine-tune: python train.py config/finetune_qa.py
"""

out_dir = 'out-stories-qa'
eval_interval = 50
eval_iters = 10
log_interval = 5

always_save_checkpoint = True

# Start from scratch optimizer but we'll load pretrained weights
init_from = 'resume'

# Use Q&A fine-tuning dataset
dataset = 'qa_finetune'

# Fine-tuning hyperparameters
gradient_accumulation_steps = 1
batch_size = 16
block_size = 128  # Shorter for Q&A

# MUST MATCH PRETRAINED MODEL ARCHITECTURE
n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.1  # Lower dropout for fine-tuning
bias = False  # Must match pretraining

# MUST MATCH PRETRAINED OPTIMIZATIONS
use_rms_norm = True  # Must match pretraining
use_rope = False  # Must match pretraining
use_swiglu = False  # Must match pretraining
gradient_checkpointing = False  # Not needed for fine-tuning
n_kv_head = 4  # Must match pretraining (GQA)

# Fine-tuning learning rate (much lower than pretraining)
learning_rate = 1e-4
max_iters = 1000
lr_decay_iters = 1000
min_lr = 1e-5
beta2 = 0.99
warmup_iters = 20

device = 'cuda'
compile = True  # PyTorch 2.0 compilation
