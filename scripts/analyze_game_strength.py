#!/usr/bin/env python3
"""
Analyze chess games to estimate player strength based on move quality.

This uses Stockfish to analyze each move and calculate:
- Average centipawn loss
- Accuracy percentage
- Blunder/mistake/inaccuracy rates
- Estimated ELO based on these metrics

Usage:
    python scripts/analyze_game_strength.py game.pgn
    python scripts/analyze_game_strength.py --dir games/
"""

import chess
import chess.engine
import chess.pgn
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import io


class MoveAnalyzer:
    """Analyze move quality using Stockfish."""

    def __init__(self, stockfish_path: str = None, depth: int = 15):
        """
        Initialize analyzer.

        Args:
            stockfish_path: Path to Stockfish binary (None = auto-detect)
            depth: Analysis depth (15 is reasonable, 20 is stronger)
        """
        self.depth = depth

        # Load Stockfish
        if stockfish_path is None:
            for path in ["/usr/games/stockfish", "/usr/bin/stockfish", "stockfish"]:
                try:
                    self.engine = chess.engine.SimpleEngine.popen_uci(path)
                    print(f"✓ Using Stockfish: {path}")
                    break
                except:
                    continue
            else:
                raise FileNotFoundError("Stockfish not found. Install with: sudo apt install stockfish")
        else:
            self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    def analyze_move(self, board: chess.Board, move: chess.Move) -> Tuple[int, int]:
        """
        Analyze a single move.

        Args:
            board: Position before the move
            move: Move to analyze

        Returns:
            (best_score, actual_score) in centipawns from current player's perspective
        """
        # Get best move evaluation
        info_before = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        best_score = info_before["score"].white().score(mate_score=10000)

        # Flip for black's perspective
        if not board.turn:
            best_score = -best_score

        # Get evaluation after the move
        board_after = board.copy()
        board_after.push(move)
        info_after = self.engine.analyse(board_after, chess.engine.Limit(depth=self.depth))
        actual_score = info_after["score"].white().score(mate_score=10000)

        # Flip for black's perspective (note: board.turn has changed)
        if board_after.turn:
            actual_score = -actual_score

        return best_score, actual_score

    def analyze_game(self, pgn_text: str) -> Dict[str, float]:
        """
        Analyze a complete game.

        Args:
            pgn_text: PGN string of the game

        Returns:
            Dictionary with metrics for white and black
        """
        # Parse PGN
        pgn_io = io.StringIO(pgn_text)
        game = chess.pgn.read_game(pgn_io)

        if game is None:
            raise ValueError("Invalid PGN")

        board = game.board()
        moves = list(game.mainline_moves())

        # Track metrics
        white_losses = []
        black_losses = []
        white_blunders = 0
        white_mistakes = 0
        white_inaccuracies = 0
        black_blunders = 0
        black_mistakes = 0
        black_inaccuracies = 0

        print(f"\nAnalyzing {len(moves)} moves (depth {self.depth})...")

        for i, move in enumerate(moves):
            print(f"  Move {i+1}/{len(moves)}...", end="\r")

            # Skip very early moves (opening theory)
            if i < 6:
                board.push(move)
                continue

            # Analyze
            best_score, actual_score = self.analyze_move(board, move)

            # Calculate centipawn loss
            cp_loss = best_score - actual_score

            # Categorize
            if board.turn:  # White moved
                white_losses.append(cp_loss)
                if cp_loss >= 300:
                    white_blunders += 1
                elif cp_loss >= 100:
                    white_mistakes += 1
                elif cp_loss >= 50:
                    white_inaccuracies += 1
            else:  # Black moved
                black_losses.append(cp_loss)
                if cp_loss >= 300:
                    black_blunders += 1
                elif cp_loss >= 100:
                    black_mistakes += 1
                elif cp_loss >= 50:
                    black_inaccuracies += 1

            board.push(move)

        print()  # New line after progress

        # Calculate averages
        white_acpl = sum(white_losses) / len(white_losses) if white_losses else 0
        black_acpl = sum(black_losses) / len(black_losses) if black_losses else 0

        # Estimate ELO based on ACPL using more realistic formula
        # Based on chess.com/lichess data:
        # ACPL 20 ≈ 2000, ACPL 50 ≈ 1500, ACPL 100 ≈ 1200, ACPL 150 ≈ 900, ACPL 250+ ≈ 600
        # Using piecewise linear approximation with minimum game length check
        def acpl_to_elo(acpl, num_moves):
            # Require at least 8 analyzed moves for reasonable estimate
            if num_moves < 8:
                return None  # Insufficient data

            if acpl <= 20:
                return 2000 + (20 - acpl) * 20  # 2000-2400 range
            elif acpl <= 50:
                return 1500 + (50 - acpl) * 16.7  # 1500-2000 range
            elif acpl <= 100:
                return 1200 + (100 - acpl) * 6  # 1200-1500 range
            elif acpl <= 150:
                return 900 + (150 - acpl) * 6  # 900-1200 range
            elif acpl <= 250:
                return 600 + (250 - acpl) * 3  # 600-900 range
            else:
                return max(400, 600 - (acpl - 250) * 2)  # Below 600

        white_elo = acpl_to_elo(white_acpl, len(white_losses))
        black_elo = acpl_to_elo(black_acpl, len(black_losses))

        return {
            "white": {
                "acpl": white_acpl,
                "blunders": white_blunders,
                "mistakes": white_mistakes,
                "inaccuracies": white_inaccuracies,
                "estimated_elo": int(white_elo) if white_elo is not None else None,
                "num_moves": len(white_losses),
            },
            "black": {
                "acpl": black_acpl,
                "blunders": black_blunders,
                "mistakes": black_mistakes,
                "inaccuracies": black_inaccuracies,
                "estimated_elo": int(black_elo) if black_elo is not None else None,
                "num_moves": len(black_losses),
            }
        }

    def close(self):
        """Close the engine."""
        self.engine.quit()


def print_analysis(results: Dict, white_name: str = "White", black_name: str = "Black"):
    """Print analysis results nicely."""
    print("\n" + "=" * 70)
    print("GAME ANALYSIS")
    print("=" * 70)

    for color, name in [("white", white_name), ("black", black_name)]:
        stats = results[color]
        print(f"\n{name} ({color.capitalize()}):")
        print(f"  Average Centipawn Loss: {stats['acpl']:.1f}")

        if stats['estimated_elo'] is not None:
            print(f"  Estimated ELO: {stats['estimated_elo']}")
        else:
            print(f"  Estimated ELO: N/A (insufficient moves: {stats['num_moves']}, need ≥8)")

        print(f"  Moves analyzed: {stats['num_moves']}")
        print(f"  Blunders (≥300cp): {stats['blunders']}")
        print(f"  Mistakes (≥100cp): {stats['mistakes']}")
        print(f"  Inaccuracies (≥50cp): {stats['inaccuracies']}")


def main():
    parser = argparse.ArgumentParser(description="Analyze chess game strength from PGN")
    parser.add_argument(
        "pgn",
        nargs="?",
        help="PGN file to analyze"
    )
    parser.add_argument(
        "--dir",
        help="Directory of PGN files to analyze"
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=15,
        help="Stockfish analysis depth (default: 15, higher = stronger but slower)"
    )
    parser.add_argument(
        "--stockfish",
        default=None,
        help="Path to Stockfish binary"
    )
    parser.add_argument(
        "--white-name",
        default="White",
        help="Name of white player (for display)"
    )
    parser.add_argument(
        "--black-name",
        default="Black",
        help="Name of black player (for display)"
    )

    args = parser.parse_args()

    if not args.pgn and not args.dir:
        parser.error("Must specify either PGN file or --dir")

    # Initialize analyzer
    analyzer = MoveAnalyzer(stockfish_path=args.stockfish, depth=args.depth)

    try:
        if args.pgn:
            # Analyze single file
            with open(args.pgn, 'r') as f:
                pgn_text = f.read()

            results = analyzer.analyze_game(pgn_text)
            print_analysis(results, args.white_name, args.black_name)

        elif args.dir:
            # Analyze all PGN files in directory
            pgn_files = list(Path(args.dir).glob("*.pgn"))
            print(f"Found {len(pgn_files)} PGN files")

            all_white_acpl = []
            all_black_acpl = []

            for pgn_file in pgn_files:
                print(f"\n{'=' * 70}")
                print(f"Analyzing: {pgn_file.name}")
                print(f"{'=' * 70}")

                with open(pgn_file, 'r') as f:
                    pgn_text = f.read()

                results = analyzer.analyze_game(pgn_text)
                print_analysis(results, args.white_name, args.black_name)

                all_white_acpl.append(results["white"]["acpl"])
                all_black_acpl.append(results["black"]["acpl"])

            # Print aggregated results
            if len(pgn_files) > 1:
                print(f"\n{'=' * 70}")
                print("AGGREGATE RESULTS")
                print(f"{'=' * 70}")
                avg_white_acpl = sum(all_white_acpl) / len(all_white_acpl)
                avg_black_acpl = sum(all_black_acpl) / len(all_black_acpl)

                # Use updated formula for aggregate ELO
                def acpl_to_elo(acpl):
                    if acpl <= 20:
                        return 2000 + (20 - acpl) * 20
                    elif acpl <= 50:
                        return 1500 + (50 - acpl) * 16.7
                    elif acpl <= 100:
                        return 1200 + (100 - acpl) * 6
                    elif acpl <= 150:
                        return 900 + (150 - acpl) * 6
                    elif acpl <= 250:
                        return 600 + (250 - acpl) * 3
                    else:
                        return max(400, 600 - (acpl - 250) * 2)

                avg_white_elo = int(acpl_to_elo(avg_white_acpl))
                avg_black_elo = int(acpl_to_elo(avg_black_acpl))

                print(f"\n{args.white_name} (across {len(pgn_files)} games):")
                print(f"  Average ACPL: {avg_white_acpl:.1f}")
                print(f"  Estimated ELO: {avg_white_elo}")

                print(f"\n{args.black_name} (across {len(pgn_files)} games):")
                print(f"  Average ACPL: {avg_black_acpl:.1f}")
                print(f"  Estimated ELO: {avg_black_elo}")

    finally:
        analyzer.close()


if __name__ == "__main__":
    main()
