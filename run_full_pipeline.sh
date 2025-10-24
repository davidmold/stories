#!/bin/bash
# Full training pipeline for Stories project
# Runs all 3 stages: Pretrain -> Prepare Q&A -> Fine-tune

set -e  # Exit on error

echo "=============================================================================="
echo "STORIES PROJECT - FULL TRAINING PIPELINE"
echo "=============================================================================="
echo ""
echo "This will run:"
echo "  Stage 1: Pretrain 40M model on 8 books (~3-4 hours on GPU)"
echo "  Stage 2: Prepare Q&A dataset (~1 minute)"
echo "  Stage 3: Fine-tune on Q&A (~10-15 minutes)"
echo ""
echo "Total estimated time: ~4-5 hours on GPU"
echo ""
read -p "Press Enter to start or Ctrl+C to cancel..."

# Check if CUDA is available
if ! python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo "WARNING: CUDA not detected! Training will be very slow."
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "=============================================================================="
echo "STAGE 1: PRETRAINING (15,000 iterations, ~3-4 hours)"
echo "=============================================================================="
echo ""

python train.py config/train_stories.py

if [ ! -f "out-stories-40m/ckpt.pt" ]; then
    echo "ERROR: Pretraining failed - checkpoint not found!"
    exit 1
fi

echo ""
echo "✓ Stage 1 complete! Model saved to out-stories-40m/ckpt.pt"
echo ""

echo "=============================================================================="
echo "STAGE 2: PREPARE Q&A DATASET (~1 minute)"
echo "=============================================================================="
echo ""

python prepare_qa_dataset.py

if [ ! -f "data/qa_finetune/train.bin" ]; then
    echo "ERROR: Q&A preparation failed!"
    exit 1
fi

echo ""
echo "✓ Stage 2 complete! Q&A dataset created in data/qa_finetune/"
echo ""

echo "=============================================================================="
echo "STAGE 3: FINE-TUNING (1,000 iterations, ~10-15 minutes)"
echo "=============================================================================="
echo ""

# Prepare checkpoint for fine-tuning
python finetune_from_pretrained.py out-stories-40m/ckpt.pt out-stories-qa

# Update config to use 'resume' mode
sed -i "s/init_from = 'scratch'/init_from = 'resume'/" config/finetune_qa.py

# Fine-tune
python train.py config/finetune_qa.py

if [ ! -f "out-stories-qa/ckpt.pt" ]; then
    echo "ERROR: Fine-tuning failed - checkpoint not found!"
    exit 1
fi

echo ""
echo "✓ Stage 3 complete! Fine-tuned model saved to out-stories-qa/ckpt.pt"
echo ""

echo "=============================================================================="
echo "TESTING COMPREHENSION"
echo "=============================================================================="
echo ""

echo "Testing pretrained model (before fine-tuning):"
python test_comprehension.py out-stories-40m/ckpt.pt > results_pretrained.txt
cat results_pretrained.txt

echo ""
echo "Testing fine-tuned model (after Q&A training):"
python test_comprehension.py out-stories-qa/ckpt.pt > results_finetuned.txt
cat results_finetuned.txt

echo ""
echo "=============================================================================="
echo "PIPELINE COMPLETE!"
echo "=============================================================================="
echo ""
echo "Results saved to:"
echo "  - results_pretrained.txt (baseline)"
echo "  - results_finetuned.txt (after Q&A training)"
echo ""
echo "Model checkpoints:"
echo "  - out-stories-40m/ckpt.pt (pretrained)"
echo "  - out-stories-qa/ckpt.pt (fine-tuned)"
echo ""
echo "To generate samples:"
echo "  python sample.py --out_dir=out-stories-qa --start='Q: Who is Alice?'"
echo ""
