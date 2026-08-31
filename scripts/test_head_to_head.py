"""
Test two chess models head-to-head.

This script helps answer: "Which training approach works better -
Chess960 (960 starting positions) or Standard Chess (one starting position + openings)?"

Usage:
    python scripts/test_head_to_head.py \
        --model1 out-chess960-llama3 \
        --model2 out-chess-standard-llama3 \
        --games 10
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


def play_game(model1, model2, model1_plays_white=True, max_moves=100):
    """
    Play one game between two models.

    Args:
        model1: First ChessPlayer instance
        model2: Second ChessPlayer instance
        model1_plays_white: If True, model1 plays white; else plays black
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

        is_model1_turn = (board.turn == chess.WHITE) == model1_plays_white

        if is_model1_turn:
            # Model 1's turn
            try:
                move = model1.get_move(board, elo=1200, temperature=0.8, num_candidates=10)
                if move is None:
                    # Model 1 failed - model 2 wins
                    result = "0-1" if model1_plays_white else "1-0"
                    return {
                        "result": result,
                        "termination": "model1_failed",
                        "moves": moves_played,
                        "game_length": len(moves_played),
                    }
            except Exception as e:
                print(f"Error getting model1 move: {e}")
                result = "0-1" if model1_plays_white else "1-0"
                return {
                    "result": result,
                    "termination": "model1_error",
                    "moves": moves_played,
                    "game_length": len(moves_played),
                }
        else:
            # Model 2's turn
            try:
                move = model2.get_move(board, elo=1200, temperature=0.8, num_candidates=10)
                if move is None:
                    # Model 2 failed - model 1 wins
                    result = "1-0" if model1_plays_white else "0-1"
                    return {
                        "result": result,
                        "termination": "model2_failed",
                        "moves": moves_played,
                        "game_length": len(moves_played),
                    }
            except Exception as e:
                print(f"Error getting model2 move: {e}")
                result = "1-0" if model1_plays_white else "0-1"
                return {
                    "result": result,
                    "termination": "model2_error",
                    "moves": moves_played,
                    "game_length": len(moves_played),
                }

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
    }


def create_pgn(moves, result, white_name, black_name):
    """Create PGN string from moves."""
    game = chess.pgn.Game()
    game.headers["Event"] = "Head-to-Head"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result
    game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")

    node = game
    board = chess.Board()
    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        node = node.add_variation(move)
        board.push(move)

    return str(game)


def run_tournament(model1_path, model2_path, num_games=10, output_dir="tournament_head_to_head"):
    """
    Run head-to-head tournament between two models.

    Args:
        model1_path: Path to first model directory
        model2_path: Path to second model directory
        num_games: Number of games to play (half with each color)
        output_dir: Directory to save PGN files
    """
    print("=" * 70)
    print("HEAD-TO-HEAD CHESS MODEL TOURNAMENT")
    print("=" * 70)

    model1_name = Path(model1_path).name
    model2_name = Path(model2_path).name

    print(f"\nModel 1: {model1_name}")
    print(f"Model 2: {model2_name}")
    print(f"Games: {num_games} ({num_games//2} each color)")
    print()

    # Load models
    print("Loading models...")
    print(f"  Loading {model1_name}...")
    model1 = ChessPlayer(model1_path)
    print(f"  ✓ {model1_name} loaded")

    print(f"  Loading {model2_name}...")
    model2 = ChessPlayer(model2_path)
    print(f"  ✓ {model2_name} loaded\n")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Track results from model1's perspective
    results = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "games": [],
    }

    # Play games
    print(f"{'Game':<6} {'White':<20} {'Black':<20} {'Result':<8} {'Moves':<6} {'Termination':<20}")
    print("-" * 90)

    for game_num in range(1, num_games + 1):
        model1_plays_white = (game_num % 2 == 1)

        game_result = play_game(
            model1,
            model2,
            model1_plays_white=model1_plays_white,
            max_moves=100
        )

        results["games"].append(game_result)

        # Interpret result from model1's perspective
        if game_result["result"] == "1-0":
            outcome_model1 = "Win" if model1_plays_white else "Loss"
        elif game_result["result"] == "0-1":
            outcome_model1 = "Loss" if model1_plays_white else "Win"
        else:
            outcome_model1 = "Draw"

        if outcome_model1 == "Win":
            results["wins"] += 1
        elif outcome_model1 == "Loss":
            results["losses"] += 1
        else:
            results["draws"] += 1

        # Print game summary
        white_name = model1_name if model1_plays_white else model2_name
        black_name = model2_name if model1_plays_white else model1_name

        print(f"{game_num:<6} {white_name:<20} {black_name:<20} {game_result['result']:<8} "
              f"{game_result['game_length']:<6} {game_result['termination']:<20}")

        # Save PGN
        pgn = create_pgn(
            game_result["moves"],
            game_result["result"],
            white_name,
            black_name
        )
        pgn_file = output_path / f"game_{game_num:03d}.pgn"
        with open(pgn_file, "w") as f:
            f.write(pgn)

    # Calculate statistics
    print("\n" + "=" * 70)
    print("TOURNAMENT RESULTS")
    print("=" * 70)

    total_games = results["wins"] + results["draws"] + results["losses"]
    win_rate = 100 * results["wins"] / total_games if total_games > 0 else 0
    draw_rate = 100 * results["draws"] / total_games if total_games > 0 else 0
    loss_rate = 100 * results["losses"] / total_games if total_games > 0 else 0

    print(f"\n{model1_name} results:")
    print(f"  Wins:   {results['wins']:<3} ({win_rate:.1f}%)")
    print(f"  Draws:  {results['draws']:<3} ({draw_rate:.1f}%)")
    print(f"  Losses: {results['losses']:<3} ({loss_rate:.1f}%)")

    print(f"\n{model2_name} results:")
    print(f"  Wins:   {results['losses']:<3} ({loss_rate:.1f}%)")
    print(f"  Draws:  {results['draws']:<3} ({draw_rate:.1f}%)")
    print(f"  Losses: {results['wins']:<3} ({win_rate:.1f}%)")

    # Average game length
    avg_length = sum(g["game_length"] for g in results["games"]) / len(results["games"])
    print(f"\nAverage game length: {avg_length:.1f} moves")

    # Performance interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    score_diff = results["wins"] - results["losses"]

    if abs(score_diff) <= 1:
        print(f"\n≈ EVEN: Models are roughly equal in strength")
        print(f"  Score difference of {abs(score_diff)} is too small to be significant")
        print(f"  with only {num_games} games. Consider running more games.")
    elif results["wins"] > results["losses"]:
        print(f"\n✓ {model1_name} WINS!")
        print(f"  {model1_name} is stronger by +{score_diff} score")
        if model1_name == "out-chess-standard-llama3":
            print(f"  Standard chess training (one position + openings) beats Chess960!")
        else:
            print(f"  Chess960 training beats standard chess training!")
    else:
        print(f"\n✓ {model2_name} WINS!")
        print(f"  {model2_name} is stronger by +{abs(score_diff)} score")
        if model2_name == "out-chess-standard-llama3":
            print(f"  Standard chess training (one position + openings) beats Chess960!")
        else:
            print(f"  Chess960 training beats standard chess training!")

    print(f"\nPGN files saved to: {output_path}/")
    print("=" * 70)

    return results


def main():
    parser = argparse.ArgumentParser(description="Head-to-head chess model tournament")
    parser.add_argument(
        "--model1",
        required=True,
        help="Path to first model directory"
    )
    parser.add_argument(
        "--model2",
        required=True,
        help="Path to second model directory"
    )
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Number of games to play (default: 10)"
    )
    parser.add_argument(
        "--output-dir",
        default="tournament_head_to_head",
        help="Directory to save PGN files (default: tournament_head_to_head)"
    )

    args = parser.parse_args()

    run_tournament(args.model1, args.model2, args.games, args.output_dir)


if __name__ == "__main__":
    main()
