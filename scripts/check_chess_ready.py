"""
Quick checker to see if you're ready to train chess model.

This verifies:
1. Dependencies installed
2. Data prepared
3. Files in correct location
4. Ready to fine-tune

Usage:
    python scripts/check_chess_ready.py
"""

from pathlib import Path
import json

def check_mark(condition, message):
    """Print checkmark or X based on condition."""
    symbol = "✓" if condition else "✗"
    print(f"{symbol} {message}")
    return condition

def main():
    print("="*70)
    print("Chess Training Readiness Check")
    print("="*70)

    all_good = True

    # Check 1: Dependencies
    print("\n[1] Dependencies")
    try:
        import chess
        import chess.pgn
        check_mark(True, "python-chess installed")
    except ImportError:
        check_mark(False, "python-chess NOT installed (run: pip install python-chess)")
        all_good = False

    try:
        import transformers
        check_mark(True, "transformers installed")
    except ImportError:
        check_mark(False, "transformers NOT installed (run: pip install transformers)")
        all_good = False

    try:
        import peft
        check_mark(True, "peft installed")
    except ImportError:
        check_mark(False, "peft NOT installed (run: pip install peft)")
        all_good = False

    try:
        import trl
        check_mark(True, "trl installed")
    except ImportError:
        check_mark(False, "trl NOT installed (run: pip install trl)")
        all_good = False

    try:
        import bitsandbytes
        check_mark(True, "bitsandbytes installed")
    except ImportError:
        check_mark(False, "bitsandbytes NOT installed (run: pip install bitsandbytes)")
        all_good = False

    # Check 2: Source PGN
    print("\n[2] Source Data")
    pgn_path = Path("data/chess/lichess_db_chess960_rated_2023-05.pgn")
    if pgn_path.exists():
        size_mb = pgn_path.stat().st_size / (1024 * 1024)
        check_mark(True, f"PGN file found ({size_mb:.0f} MB)")
    else:
        check_mark(False, f"PGN file NOT found at {pgn_path}")
        all_good = False

    # Check 3: Prepared data
    print("\n[3] Prepared Training Data")
    train_path = Path("data/chess/train.jsonl")
    val_path = Path("data/chess/val.jsonl")

    if train_path.exists():
        # Count lines
        with open(train_path) as f:
            train_count = sum(1 for _ in f)
        size_mb = train_path.stat().st_size / (1024 * 1024)
        check_mark(True, f"Training data found ({train_count:,} samples, {size_mb:.1f} MB)")

        # Verify format
        with open(train_path) as f:
            try:
                sample = json.loads(f.readline())
                has_text = "text" in sample
                check_mark(has_text, "Training data format valid" if has_text else "Invalid format (missing 'text' field)")
                if not has_text:
                    all_good = False
            except:
                check_mark(False, "Training data corrupted (invalid JSON)")
                all_good = False
    else:
        check_mark(False, "Training data NOT found (run: python scripts/prepare_chess_data.py)")
        all_good = False

    if val_path.exists():
        with open(val_path) as f:
            val_count = sum(1 for _ in f)
        size_mb = val_path.stat().st_size / (1024 * 1024)
        check_mark(True, f"Validation data found ({val_count:,} samples, {size_mb:.1f} MB)")
    else:
        check_mark(False, "Validation data NOT found")
        all_good = False

    # Check 4: GPU
    print("\n[4] Hardware")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        check_mark(cuda_available, "CUDA available" if cuda_available else "CUDA NOT available (CPU training will be very slow)")

        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            check_mark(True, f"GPU: {gpu_name} ({gpu_memory:.1f} GB)")

            bf16_supported = torch.cuda.is_bf16_supported()
            check_mark(bf16_supported, "BF16 supported" if bf16_supported else "BF16 NOT supported (will use FP16)")
    except:
        check_mark(False, "Could not check GPU status")

    # Check 5: Scripts
    print("\n[5] Training Scripts")
    prep_script = Path("scripts/prepare_chess_data.py")
    check_mark(prep_script.exists(), "Data prep script available")

    # Summary
    print("\n" + "="*70)
    if all_good and train_path.exists():
        print("✓ ALL CHECKS PASSED - READY TO TRAIN!")
        print("="*70)
        print("\nNext steps:")
        print("1. Create fine-tuning script:")
        print("   - See docs/chess-implementation-plan.md")
        print("   - Copy code from Phase 2")
        print("\n2. Run training:")
        print("   python scripts/finetune_chess_llama.py")
        print("\nExpected training time: 2-4 hours")
        print("Expected GPU usage: ~14GB")
    elif not train_path.exists():
        print("⚠ READY TO PREPARE DATA")
        print("="*70)
        print("\nRun data preparation:")
        print("  python scripts/prepare_chess_data.py")
        print("\nThis will take 30-60 minutes and create:")
        print("  - data/chess/train.jsonl (~500k samples)")
        print("  - data/chess/val.jsonl (~25k samples)")
    else:
        print("✗ SOME CHECKS FAILED")
        print("="*70)
        print("\nFix the issues marked with ✗ above, then re-run this script.")

if __name__ == "__main__":
    main()
