"""
Test chess models against random legal move baseline.

This script helps answer: "Is the model actually learning chess strategy,
or just generating legal moves randomly?"

Tests:
1. Model vs Random Legal Moves
2. Model win rate, draw rate, loss rate
3. Average game length
4. Move quality (if model plays better moves than random)

Usage:
    python scripts/test_vs_random.py --model out-chess-standard-llama3 --games 20
"""

import argparse
import sys
import random
from pathlib import Path
import chess
import chess.pgn
from datetime import datetime

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent))
from play_chess import ChessPlayer


def play_game_vs_random(model, model_plays_white=True, max_moves=100):
    """
    Play one game: model vs random legal moves.

    Args:
        model: ChessPlayer instance
        model_plays_white: If True, model plays white; else plays black
        max_moves: Maximum moves before declaring draw

    Returns:
        dict with result, moves, game_length
    """
    board = chess.Board()
    moves_played = []

    for move_num in range(max_moves):
        # Check if game is over
        if board.is_game_over():
            break

        is_model_turn = (board.turn == chess.WHITE) == model_plays_white

        if is_model_turn:
            # Model's turn
            try:
                move = model.get_move(board, elo=1200, temperature=0.8, num_candidates=10)
                if move is None:
                    # Model failed to generate legal move - random fallback won
                    result = "0-1" if model_plays_white else "1-0"
                    return {
                        "result": result,
                        "termination": "model_failed",
                        "moves": moves_played,
                        "game_length": len(moves_played),
                        "pgn": create_pgn(moves_played, result, model_plays_white)
                    }
            except Exception as e:
                print(f"Error getting model move: {e}")
                result = "0-1" if model_plays_white else "1-0"
                return {
                    "result": result,
                    "termination": "model_error",
                    "moves": moves_played,
                    "game_length": len(moves_played),
                    "pgn": create_pgn(moves_played, result, model_plays_white)
                }
        else:
            # Random's turn - pick random legal move
            legal_moves = list(board.legal_moves)
            move = random.choice(legal_moves)

        board.push(move)
        moves_played.append(move.uci())

    # Determine result
    if board.is_checkmate():
        # Winner is the side that just moved
        if board.turn == chess.WHITE:
            result = "0-1"  # Black wins
            termination = "checkmate"
        else:
            result = "1-0"  # White wins
            termination = "checkmate"
    elif board.is_stalemate():
        result = "1/2-1/2"
        termination = "stalemate"
    elif board.is_insufficient_material():
        result = "1/2-1/2"
        termination = "insufficient_material"
    elif board.is_fifty_moves():
        result = "1/2-1/2"
        termination = "fifty_moves"
    elif board.is_repetition():
        result = "1/2-1/2"
        termination = "repetition"
    else:
        result = "1/2-1/2"
        termination = "max_moves"

    return {
        "result": result,
        "termination": termination,
        "moves": moves_played,
        "game_length": len(moves_played),
        "pgn": create_pgn(moves_played, result, model_plays_white)
    }


def create_pgn(moves, result, model_plays_white):
    """Create PGN string from moves."""
    game = chess.pgn.Game()
    game.headers["Event"] = "Model vs Random"
    game.headers["White"] = "Model" if model_plays_white else "Random"
    game.headers["Black"] = "Random" if model_plays_white else "Model"
    game.headers["Result"] = result
    game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")

    node = game
    board = chess.Board()
    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        node = node.add_variation(move)
        board.push(move)

    return str(game)


def run_tournament(model_path, num_games=20, output_dir="tournament_results"):
    """
    Run tournament: model vs random legal moves.

    Args:
        model_path: Path to model directory
        num_games: Number of games to play (half as white, half as black)
        output_dir: Directory to save PGN files
    """
    print("=" * 70)
    print("MODEL VS RANDOM LEGAL MOVES TEST")
    print("=" * 70)
    print(f"\nModel: {model_path}")
    print(f"Games: {num_games} ({num_games//2} as white, {num_games//2} as black)")
    print()

    # Load model
    print("Loading model...")
    model = ChessPlayer(model_path)
    print("✓ Model loaded\n")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Track results
    results = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "games": [],
    }

    # Play games
    print(f"{'Game':<6} {'Color':<7} {'Result':<8} {'Moves':<6} {'Termination':<20}")
    print("-" * 70)

    for game_num in range(1, num_games + 1):
        model_plays_white = (game_num % 2 == 1)

        game_result = play_game_vs_random(
            model,
            model_plays_white=model_plays_white,
            max_moves=100
        )

        results["games"].append(game_result)

        # Interpret result from model's perspective
        if game_result["result"] == "1-0":
            outcome = "Win" if model_plays_white else "Loss"
        elif game_result["result"] == "0-1":
            outcome = "Loss" if model_plays_white else "Win"
        else:
            outcome = "Draw"

        if outcome == "Win":
            results["wins"] += 1
        elif outcome == "Loss":
            results["losses"] += 1
        else:
            results["draws"] += 1

        # Print game summary
        color = "White" if model_plays_white else "Black"
        print(f"{game_num:<6} {color:<7} {outcome:<8} {game_result['game_length']:<6} {game_result['termination']:<20}")

        # Save PGN
        pgn_file = output_path / f"game_{game_num:03d}.pgn"
        with open(pgn_file, "w") as f:
            f.write(game_result["pgn"])

    # Calculate statistics
    print("\n" + "=" * 70)
    print("TOURNAMENT RESULTS")
    print("=" * 70)

    total_games = results["wins"] + results["draws"] + results["losses"]
    win_rate = 100 * results["wins"] / total_games if total_games > 0 else 0
    draw_rate = 100 * results["draws"] / total_games if total_games > 0 else 0
    loss_rate = 100 * results["losses"] / total_games if total_games > 0 else 0

    print(f"\nGames played: {total_games}")
    print(f"Wins:  {results['wins']:<3} ({win_rate:.1f}%)")
    print(f"Draws: {results['draws']:<3} ({draw_rate:.1f}%)")
    print(f"Losses: {results['losses']:<3} ({loss_rate:.1f}%)")

    # Average game length
    avg_length = sum(g["game_length"] for g in results["games"]) / len(results["games"])
    print(f"\nAverage game length: {avg_length:.1f} moves")

    # Performance interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if win_rate < 40:
        print("\n⚠️  CONCERN: Model is not significantly better than random!")
        print("   Win rate < 40% suggests the model may just be generating")
        print("   legal moves without strategic understanding.")
        print("   Expected: Good models should win 60-80% vs random.")
    elif win_rate < 60:
        print("\n⚙️  MARGINAL: Model shows some strategic ability")
        print("   Win rate 40-60% suggests basic chess understanding but")
        print("   needs improvement. Better than random but not by much.")
    elif win_rate < 80:
        print("\n✓  GOOD: Model has learned chess strategy!")
        print("   Win rate 60-80% indicates the model understands chess")
        print("   concepts beyond just legal moves. This is expected for")
        print("   800-1000 ELO models.")
    else:
        print("\n✓✓ EXCELLENT: Model plays much better than random!")
        print("   Win rate 80%+ is very strong. Model has learned significant")
        print("   chess strategy and patterns.")

    print(f"\nPGN files saved to: {output_path}/")
    print("=" * 70)

    return results


def main():
    parser = argparse.ArgumentParser(description="Test chess model vs random legal moves")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to model directory (e.g., out-chess-standard-llama3)"
    )
    parser.add_argument(
        "--games",
        type=int,
        default=20,
        help="Number of games to play (default: 20)"
    )
    parser.add_argument(
        "--output-dir",
        default="tournament_vs_random",
        help="Directory to save PGN files (default: tournament_vs_random)"
    )

    args = parser.parse_args()

    run_tournament(args.model, args.games, args.output_dir)


if __name__ == "__main__":
    main()
