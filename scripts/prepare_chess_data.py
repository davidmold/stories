"""
Extract training positions from Chess960 PGN files.

This script:
1. Reads Chess960 games from PGN
2. Filters by ELO range (club players)
3. Extracts positions after opening phase
4. Saves as JSONL for training

Usage:
    python scripts/prepare_chess_data.py
"""

import chess.pgn
import chess
import json
from pathlib import Path
from tqdm import tqdm
import argparse

def extract_positions(
    pgn_path,
    output_path,
    min_elo=1000,
    max_elo=1600,
    skip_opening_plies=8,
    max_games=None,
    keep_last_k_moves=8
):
    """
    Extract position samples from Chess960 PGN.

    Args:
        pgn_path: Path to PGN file
        output_path: Output JSONL path
        min_elo/max_elo: Rating range (1000-1600 = club players)
        skip_opening_plies: Skip first N moves (avoid opening theory)
        max_games: Limit number of games (None = all)
        keep_last_k_moves: How many recent moves to include in history
    """
    samples = []
    games_processed = 0
    games_skipped = 0

    print(f"Reading PGN from: {pgn_path}")
    print(f"ELO range: {min_elo}-{max_elo}")
    print(f"Skipping first {skip_opening_plies} plies")
    if max_games:
        print(f"Processing up to {max_games:,} games\n")
    else:
        print("Processing all games\n")

    with open(pgn_path) as f:
        pbar = tqdm(desc="Processing games", unit=" games")

        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            if max_games and games_processed >= max_games:
                break

            # Filter by rating
            try:
                white_elo = int(game.headers.get("WhiteElo", 0))
                black_elo = int(game.headers.get("BlackElo", 0))

                if white_elo == 0 or black_elo == 0:
                    games_skipped += 1
                    continue

                avg_elo = (white_elo + black_elo) / 2

                if not (min_elo <= avg_elo <= max_elo):
                    games_skipped += 1
                    continue
            except (ValueError, TypeError):
                games_skipped += 1
                continue

            # Accept both Chess960 and standard chess
            # Standard chess games typically have no Variant header or Variant="Standard"
            variant = game.headers.get("Variant", "Standard")
            # Skip other variants (Crazyhouse, etc.) but accept Chess960 and Standard
            if variant not in ["Chess960", "From Position", "Standard", ""]:
                games_skipped += 1
                continue

            # Get game result
            result = game.headers.get("Result", "*")
            if result == "*":  # Skip unfinished games
                games_skipped += 1
                continue

            # Extract positions from this game
            board = game.board()
            moves = list(game.mainline_moves())
            history = []

            game_positions = 0

            for ply, move in enumerate(moves, 1):
                # Skip opening (avoid opening theory memorization)
                if ply <= skip_opening_plies:
                    board.push(move)
                    history.append(move.uci())
                    continue

                # Create training sample
                sample = {
                    "fen": board.fen(),
                    "history": history[-keep_last_k_moves:],  # Last K moves for context
                    "next_move": move.uci(),
                    "elo": int(avg_elo),
                    "result": result,
                    "ply": ply,
                    "white_elo": white_elo,
                    "black_elo": black_elo,
                }

                samples.append(sample)
                game_positions += 1

                # Update board state
                board.push(move)
                history.append(move.uci())

            games_processed += 1
            pbar.update(1)
            pbar.set_postfix({
                'positions': len(samples),
                'skipped': games_skipped
            })

        pbar.close()

    # Save to JSONL
    print(f"\n{'='*70}")
    print(f"Extraction complete!")
    print(f"{'='*70}")
    print(f"Games processed: {games_processed:,}")
    print(f"Games skipped: {games_skipped:,}")
    print(f"Total positions: {len(samples):,}")
    print(f"Avg positions/game: {len(samples)/max(games_processed, 1):.1f}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nWriting to: {output_path}")
    with open(output_path, 'w') as f:
        for sample in tqdm(samples, desc="Writing JSONL"):
            f.write(json.dumps(sample) + '\n')

    # Calculate file size
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Output file size: {file_size_mb:.1f} MB")

    return samples


def format_for_training(input_file, output_file, format_type="llama3"):
    """
    Convert raw positions to instruction format for LLM training.

    Args:
        input_file: JSONL file with raw positions
        output_file: Output JSONL with formatted prompts
        format_type: "llama3" or "tinyllama"
    """
    print(f"\n{'='*70}")
    print(f"Formatting for training ({format_type})")
    print(f"{'='*70}")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    formatted_count = 0

    with open(input_file) as f_in, open(output_file, 'w') as f_out:
        for line in tqdm(f_in, desc="Formatting samples"):
            sample = json.loads(line)

            # Create instruction
            history_str = ' '.join(sample['history']) if sample['history'] else "None"

            instruction = f"""You are a chess player rated {sample['elo']} ELO playing Chess960.

Current position (FEN): {sample['fen']}
Recent moves: {history_str}

What is your next move? Respond with only the UCI move."""

            response = sample['next_move']

            # Format based on model type
            if format_type == "llama3":
                # Llama 3 chat format
                text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}<|eot_id|>"""

            elif format_type == "tinyllama":
                # TinyLlama/ChatML format
                text = f"""<|user|>
{instruction}</s>
<|assistant|>
{response}</s>"""

            else:
                raise ValueError(f"Unknown format type: {format_type}")

            formatted_sample = {
                "text": text,
                "elo": sample['elo'],
                "ply": sample['ply']
            }

            f_out.write(json.dumps(formatted_sample) + '\n')
            formatted_count += 1

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nFormatted {formatted_count:,} samples")
    print(f"Output file size: {file_size_mb:.1f} MB")


def split_dataset(input_file, train_file, val_file, val_ratio=0.05, shuffle=True):
    """
    Split dataset into train/validation sets.

    Args:
        input_file: Input JSONL file
        train_file: Output training file
        val_file: Output validation file
        val_ratio: Fraction for validation (default 5%)
        shuffle: Whether to shuffle before splitting
    """
    print(f"\n{'='*70}")
    print(f"Splitting dataset")
    print(f"{'='*70}")

    # Read all lines
    with open(input_file) as f:
        lines = f.readlines()

    total = len(lines)
    print(f"Total samples: {total:,}")

    # Shuffle if requested
    if shuffle:
        import random
        random.seed(42)  # For reproducibility
        random.shuffle(lines)
        print("Shuffled dataset")

    # Split
    split_idx = int(total * (1 - val_ratio))
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]

    print(f"Train samples: {len(train_lines):,} ({(1-val_ratio)*100:.1f}%)")
    print(f"Val samples: {len(val_lines):,} ({val_ratio*100:.1f}%)")

    # Write splits
    Path(train_file).parent.mkdir(parents=True, exist_ok=True)
    Path(val_file).parent.mkdir(parents=True, exist_ok=True)

    with open(train_file, 'w') as f:
        f.writelines(train_lines)

    with open(val_file, 'w') as f:
        f.writelines(val_lines)

    print(f"\nTrain file: {train_file}")
    print(f"Val file: {val_file}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Chess960 training data")
    parser.add_argument(
        "--pgn",
        default="data/chess/lichess_db_chess960_rated_2023-05.pgn",
        help="Path to input PGN file"
    )
    parser.add_argument(
        "--output-dir",
        default="data/chess",
        help="Output directory for processed files"
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=1000,
        help="Minimum ELO rating"
    )
    parser.add_argument(
        "--max-elo",
        type=int,
        default=1600,
        help="Maximum ELO rating"
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=10000,
        help="Maximum number of games to process (None = all)"
    )
    parser.add_argument(
        "--skip-opening",
        type=int,
        default=8,
        help="Skip first N plies (avoid opening theory)"
    )
    parser.add_argument(
        "--format",
        choices=["llama3", "tinyllama"],
        default="llama3",
        help="Output format for training"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract positions
    positions_file = output_dir / "chess960_positions.jsonl"
    print(f"{'='*70}")
    print(f"STEP 1: Extract positions from PGN")
    print(f"{'='*70}\n")

    extract_positions(
        pgn_path=args.pgn,
        output_path=positions_file,
        min_elo=args.min_elo,
        max_elo=args.max_elo,
        skip_opening_plies=args.skip_opening,
        max_games=args.max_games,
    )

    # Step 2: Format for training
    formatted_file = output_dir / "chess960_formatted.jsonl"
    format_for_training(
        input_file=positions_file,
        output_file=formatted_file,
        format_type=args.format
    )

    # Step 3: Split into train/val
    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "val.jsonl"
    split_dataset(
        input_file=formatted_file,
        train_file=train_file,
        val_file=val_file,
        val_ratio=0.05
    )

    print(f"\n{'='*70}")
    print(f"✓ DATA PREPARATION COMPLETE!")
    print(f"{'='*70}")
    print(f"\nReady to train! Your files:")
    print(f"  - Training: {train_file}")
    print(f"  - Validation: {val_file}")
    print(f"\nNext step:")
    print(f"  python scripts/finetune_chess_llama.py")


if __name__ == "__main__":
    main()
