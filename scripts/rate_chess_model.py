#!/usr/bin/env python3
"""
Rate the chess LLM by playing it against Stockfish at various ELO levels.

This script:
1. Plays multiple games against Stockfish at different strength levels
2. Calculates win/loss/draw statistics
3. Estimates the LLM's ELO rating

Usage:
    python scripts/rate_chess_model.py --games 10 --model out-chess960-llama3
"""

import chess
import chess.engine
import chess.pgn
import argparse
from pathlib import Path
import sys
import time
import datetime
from typing import List, Tuple, Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.play_chess import ChessPlayer


class RatingCalculator:
    """Calculate ELO rating from tournament results."""

    def __init__(self):
        self.results = []  # List of (opponent_elo, result) where result is 1=win, 0.5=draw, 0=loss

    def add_result(self, opponent_elo: int, result: float):
        """Add a game result."""
        self.results.append((opponent_elo, result))

    def estimate_rating(self) -> Tuple[int, int, int]:
        """
        Estimate player's ELO rating using simple performance rating.

        Returns:
            (estimated_elo, lower_bound, upper_bound)
        """
        if not self.results:
            return 1200, 1000, 1400

        # Calculate performance rating
        # PR = average opponent rating + 400 * (W - L) / N
        # where W = wins, L = losses, N = total games

        total_score = sum(result for _, result in self.results)
        avg_opponent = sum(opp for opp, _ in self.results) / len(self.results)
        num_games = len(self.results)

        # Simple performance rating formula
        win_percentage = total_score / num_games

        # Convert win percentage to rating difference
        # This is a simplified version of the ELO formula
        if win_percentage == 0:
            rating_diff = -400
        elif win_percentage == 1.0:
            rating_diff = 400
        else:
            # Approximate: 100 points ≈ 64% win rate
            # Using logistic curve approximation
            rating_diff = 400 * (2 * win_percentage - 1)

        estimated_elo = int(avg_opponent + rating_diff)

        # Calculate confidence interval (rough estimate)
        margin = int(200 / (num_games ** 0.5))  # Decreases with more games

        return estimated_elo, estimated_elo - margin, estimated_elo + margin


def play_game(
    llm_player: ChessPlayer,
    stockfish: chess.engine.SimpleEngine,
    stockfish_elo: int,
    llm_is_white: bool,
    time_limit: float = None,
    max_moves: int = 100,
    num_candidates: int = 10
) -> Tuple[Optional[str], List[str], int]:
    """
    Play one game between LLM and Stockfish.

    Args:
        llm_player: The LLM chess player
        stockfish: Stockfish engine
        stockfish_elo: Stockfish's ELO rating for this game
        llm_is_white: Whether LLM plays as white
        time_limit: Time limit per move for Stockfish (seconds)
        max_moves: Maximum number of moves before declaring draw
        num_candidates: Number of candidate moves for LLM

    Returns:
        (result, moves, num_moves) where result is "1-0", "0-1", "1/2-1/2", or None
    """
    board = chess.Board()
    moves = []

    # Configure Stockfish strength
    # For ELO < 1350, use time handicap instead of UCI_Elo
    if stockfish_elo >= 1350:
        stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": stockfish_elo})
        # Use reasonable time
        if time_limit is None:
            time_limit = 0.1
    else:
        # Disable strength limit, use very short time to simulate low ELO
        stockfish.configure({"UCI_LimitStrength": False})
        if time_limit is None:
            # Rough mapping: 800 ELO ≈ 0.001s, 1000 ≈ 0.005s, 1200 ≈ 0.01s
            time_limit = max(0.001, (stockfish_elo - 700) / 50000)

    for move_num in range(max_moves):
        if board.is_game_over():
            break

        # Determine whose turn it is
        if board.turn == chess.WHITE:
            is_llm_turn = llm_is_white
        else:
            is_llm_turn = not llm_is_white

        # Get move
        if is_llm_turn:
            move = llm_player.get_move(board, elo=1200, temperature=0.8, num_candidates=num_candidates)
        else:
            result = stockfish.play(board, chess.engine.Limit(time=time_limit))
            move = result.move

        # Make move
        board.push(move)
        moves.append(move.uci())

    # Determine result
    if board.is_checkmate():
        if board.turn == chess.WHITE:  # Black won
            result = "0-1"
        else:  # White won
            result = "1-0"
    elif board.is_stalemate() or board.is_insufficient_material():
        result = "1/2-1/2"
    elif move_num >= max_moves - 1:
        result = "1/2-1/2"  # Draw by move limit
    else:
        result = None

    return result, moves, len(moves)


def save_game_pgn(moves: List[str], result: str, stockfish_elo: int, llm_is_white: bool,
                  game_num: int, output_dir: Path):
    """
    Save game to PGN file.

    Args:
        moves: List of UCI move strings
        result: Game result ("1-0", "0-1", "1/2-1/2")
        stockfish_elo: Stockfish's ELO for this game
        llm_is_white: Whether LLM played as white
        game_num: Game number
        output_dir: Directory to save PGN
    """
    # Create game
    game = chess.pgn.Game()

    # Set headers
    game.headers["Event"] = "LLM Rating Tournament"
    game.headers["Date"] = datetime.datetime.now().strftime("%Y.%m.%d")
    game.headers["Round"] = str(game_num)

    if llm_is_white:
        game.headers["White"] = "LLM"
        game.headers["Black"] = f"Stockfish ({stockfish_elo})"
        game.headers["WhiteElo"] = "?"
        game.headers["BlackElo"] = str(stockfish_elo)
    else:
        game.headers["White"] = f"Stockfish ({stockfish_elo})"
        game.headers["Black"] = "LLM"
        game.headers["WhiteElo"] = str(stockfish_elo)
        game.headers["BlackElo"] = "?"

    game.headers["Result"] = result if result else "*"

    # Add moves
    node = game
    board = chess.Board()
    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        node = node.add_variation(move)
        board.push(move)

    # Save to file
    filename = output_dir / f"game_{game_num:03d}_elo{stockfish_elo}{'_white' if llm_is_white else '_black'}.pgn"
    with open(filename, 'w') as f:
        print(game, file=f)

    return filename


def run_tournament(
    model_path: str,
    games_per_level: int = 5,
    elo_levels: List[int] = None,
    stockfish_path: str = None,
    num_candidates: int = 10,
    save_pgn: bool = True,
    pgn_dir: str = "tournament_games"
):
    """
    Run a tournament against Stockfish at various levels.

    Args:
        model_path: Path to the LLM model
        games_per_level: Number of games to play at each ELO level
        elo_levels: List of Stockfish ELO levels to test against
        stockfish_path: Path to Stockfish binary (None = auto-detect)
        num_candidates: Number of candidate moves for LLM
        save_pgn: Whether to save games to PGN files
        pgn_dir: Directory to save PGN files
    """
    if elo_levels is None:
        # Use time handicap for ELO < 1350, UCI_Elo for >= 1350
        elo_levels = [800, 1000, 1200, 1350, 1500]

    # Create PGN directory
    if save_pgn:
        pgn_path = Path(pgn_dir)
        pgn_path.mkdir(exist_ok=True)
        print(f"Saving PGN files to: {pgn_path.absolute()}")

    print("=" * 70)
    print("LLM Chess Rating Tournament")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Games per level: {games_per_level}")
    print(f"ELO levels: {elo_levels}")
    print(f"Candidate moves: {num_candidates}")
    print()

    # Load LLM
    print("Loading LLM model...")
    llm_player = ChessPlayer(model_path=model_path)
    print()

    # Load Stockfish
    print("Loading Stockfish...")
    if stockfish_path is None:
        # Try common locations
        for path in ["/usr/games/stockfish", "/usr/bin/stockfish", "stockfish"]:
            try:
                stockfish = chess.engine.SimpleEngine.popen_uci(path)
                print(f"✓ Found Stockfish at: {path}")
                break
            except:
                continue
        else:
            print("✗ Stockfish not found!")
            print("Install with: sudo apt install stockfish")
            return
    else:
        stockfish = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    print()

    # Run tournament
    calculator = RatingCalculator()
    total_games = len(elo_levels) * games_per_level
    game_num = 0

    for elo in elo_levels:
        print(f"\n{'=' * 70}")
        print(f"Playing against Stockfish ELO {elo}")
        print(f"{'=' * 70}")

        wins = 0
        losses = 0
        draws = 0

        for game in range(games_per_level):
            game_num += 1
            llm_is_white = (game % 2 == 0)  # Alternate colors

            color = "White" if llm_is_white else "Black"
            print(f"\nGame {game_num}/{total_games} (LLM as {color})...", end=" ", flush=True)

            start_time = time.time()
            result, moves, num_moves = play_game(
                llm_player, stockfish, elo, llm_is_white,
                num_candidates=num_candidates
            )
            elapsed = time.time() - start_time

            # Interpret result from LLM's perspective
            if result == "1-0":
                if llm_is_white:
                    llm_result = 1.0
                    wins += 1
                    outcome = "WIN"
                else:
                    llm_result = 0.0
                    losses += 1
                    outcome = "LOSS"
            elif result == "0-1":
                if llm_is_white:
                    llm_result = 0.0
                    losses += 1
                    outcome = "LOSS"
                else:
                    llm_result = 1.0
                    wins += 1
                    outcome = "WIN"
            else:
                llm_result = 0.5
                draws += 1
                outcome = "DRAW"

            calculator.add_result(elo, llm_result)

            print(f"{outcome} ({num_moves} moves, {elapsed:.1f}s)")

            # Save PGN
            if save_pgn:
                pgn_file = save_game_pgn(moves, result, elo, llm_is_white, game_num, pgn_path)
                print(f"  Saved: {pgn_file.name}")

        # Summary for this level
        total = wins + losses + draws
        score = wins + 0.5 * draws
        percentage = (score / total) * 100
        print(f"\nResults vs ELO {elo}: +{wins} ={draws} -{losses} ({percentage:.1f}%)")

    # Final rating estimate
    print(f"\n{'=' * 70}")
    print("FINAL RATING ESTIMATE")
    print(f"{'=' * 70}")

    estimated, lower, upper = calculator.estimate_rating()
    print(f"Estimated ELO: {estimated} (range: {lower}-{upper})")
    print(f"Based on {total_games} games")

    # Close engine
    stockfish.quit()

    return estimated, lower, upper


def main():
    parser = argparse.ArgumentParser(description="Rate chess LLM against Stockfish")
    parser.add_argument(
        "--model",
        default="out-chess960-llama3",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--games",
        type=int,
        default=5,
        help="Number of games per ELO level (default: 5)"
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[800, 1000, 1200, 1350, 1500],
        help="Stockfish ELO levels to test (default: 800 1000 1200 1350 1500). Below 1350 uses time handicap."
    )
    parser.add_argument(
        "--stockfish",
        default=None,
        help="Path to Stockfish binary (default: auto-detect)"
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=10,
        help="Number of candidate moves to generate (default: 10)"
    )
    parser.add_argument(
        "--pgn-dir",
        default="tournament_games",
        help="Directory to save PGN files (default: tournament_games)"
    )
    parser.add_argument(
        "--no-pgn",
        action="store_true",
        help="Don't save PGN files"
    )

    args = parser.parse_args()

    run_tournament(
        model_path=args.model,
        games_per_level=args.games,
        elo_levels=args.levels,
        stockfish_path=args.stockfish,
        num_candidates=args.candidates,
        save_pgn=not args.no_pgn,
        pgn_dir=args.pgn_dir
    )


if __name__ == "__main__":
    main()
