# Extended training configuration for better chess understanding
# This config aims for 80%+ legal move accuracy
# Expected time: ~3-4 hours on A100, ~10 hours on RTX 5060 Ti

import os

# Model selection
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
OUTPUT_DIR = "out-chess960-llama3-extended"

# Data paths
TRAIN_DATA = "data/chess/train.jsonl"
VAL_DATA = "data/chess/val.jsonl"

# Training hyperparameters - IMPROVED
MAX_STEPS = 10000  # 5x more training (was 2000)
BATCH_SIZE = 16  # Larger if you have A100, keep at 8 for RTX 5060 Ti
GRADIENT_ACCUM_STEPS = 2  # Effective batch = 32
LEARNING_RATE = 1e-4  # Lower for fine-grained learning (was 2e-4)
MAX_SEQ_LENGTH = 256

# LoRA configuration - IMPROVED
LORA_R = 32  # 4x more capacity (was 8)
LORA_ALPHA = 64  # Scale with R (was 16)
LORA_DROPOUT = 0.05

# Evaluation and saving
EVAL_STEPS = 500
SAVE_STEPS = 1000  # Save less frequently for longer runs
LOGGING_STEPS = 10

# Note: Adjust BATCH_SIZE based on your GPU:
# - A100 40GB: BATCH_SIZE = 16-24
# - A100 80GB: BATCH_SIZE = 32
# - RTX 5060 Ti 16GB: BATCH_SIZE = 8-12
