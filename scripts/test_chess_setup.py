"""
Quick test to verify chess setup and PGN file.

This checks:
1. python-chess is installed
2. PGN file exists and is readable
3. Can extract a sample game

Usage:
    python scripts/test_chess_setup.py
"""

import sys
from pathlib import Path

def test_chess_library():
    """Test if python-chess is installed."""
    print("Testing chess library...")
    try:
        import chess
        import chess.pgn
        print(f"✓ python-chess installed (version: {chess.__version__ if hasattr(chess, '__version__') else 'unknown'})")
        return True
    except ImportError:
        print("✗ python-chess not installed")
        print("\nInstall with:")
        print("  pip install python-chess")
        return False


def test_pgn_file(pgn_path="data/chess/lichess_db_chess960_rated_2023-05.pgn"):
    """Test if PGN file exists and is readable."""
    print(f"\nTesting PGN file: {pgn_path}")

    path = Path(pgn_path)
    if not path.exists():
        print(f"✗ File not found: {pgn_path}")
        return False

    file_size = path.stat().st_size / (1024 * 1024)
    print(f"✓ File found ({file_size:.1f} MB)")

    # Try to read first game
    try:
        import chess.pgn

        with open(pgn_path) as f:
            game = chess.pgn.read_game(f)

            if game is None:
                print("✗ Could not read game from PGN")
                return False

            print(f"✓ Successfully read sample game")
            print(f"\nSample game headers:")
            for key in ['Event', 'White', 'Black', 'Result', 'WhiteElo', 'BlackElo', 'Variant']:
                value = game.headers.get(key, 'N/A')
                print(f"  {key}: {value}")

            # Count moves
            moves = list(game.mainline_moves())
            print(f"\nMoves in game: {len(moves)}")
            print(f"First 5 moves: {' '.join([m.uci() for m in moves[:5]])}")

        return True

    except Exception as e:
        print(f"✗ Error reading PGN: {e}")
        return False


def estimate_positions(pgn_path="data/chess/lichess_db_chess960_rated_2023-05.pgn",
                       sample_games=100):
    """Estimate how many training positions we can extract."""
    print(f"\n{'='*70}")
    print(f"Estimating dataset size...")
    print(f"{'='*70}")

    import chess.pgn

    total_games = 0
    total_positions = 0
    skip_opening = 8

    with open(pgn_path) as f:
        for i in range(sample_games):
            game = chess.pgn.read_game(f)
            if game is None:
                break

            moves = list(game.mainline_moves())
            positions_in_game = max(0, len(moves) - skip_opening)

            total_games += 1
            total_positions += positions_in_game

    if total_games == 0:
        print("Could not read any games")
        return

    avg_positions_per_game = total_positions / total_games
    print(f"\nSample statistics (from {total_games} games):")
    print(f"  Avg positions/game: {avg_positions_per_game:.1f}")
    print(f"  Total positions sampled: {total_positions:,}")

    # Estimate for full file
    file_size_mb = Path(pgn_path).stat().st_size / (1024 * 1024)

    # Rough estimate: ~1 game per 7-10 KB
    estimated_games = int(file_size_mb * 1024 / 8)
    estimated_positions = int(estimated_games * avg_positions_per_game)

    print(f"\nEstimated full dataset:")
    print(f"  Total games (estimate): ~{estimated_games:,}")
    print(f"  Total positions (estimate): ~{estimated_positions:,}")
    print(f"\nWith max_games=10000:")
    print(f"  Expected positions: ~{int(10000 * avg_positions_per_game):,}")


def main():
    print("="*70)
    print("Chess Training Setup Test")
    print("="*70)

    # Test chess library
    if not test_chess_library():
        sys.exit(1)

    # Test PGN file
    pgn_path = "data/chess/lichess_db_chess960_rated_2023-05.pgn"
    if not test_pgn_file(pgn_path):
        sys.exit(1)

    # Estimate dataset size
    estimate_positions(pgn_path)

    print(f"\n{'='*70}")
    print("✓ ALL TESTS PASSED!")
    print("="*70)
    print("\nReady to prepare data:")
    print("  python scripts/prepare_chess_data.py")


if __name__ == "__main__":
    main()
