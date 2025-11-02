"""
Play chess with your fine-tuned Chess960 model.

This script allows you to:
1. Play against the model interactively
2. Watch the model play itself
3. Test specific positions

Usage:
    # Interactive play (you vs model)
    python scripts/play_chess.py

    # Watch model play itself
    python scripts/play_chess.py --self-play

    # Test specific position
    python scripts/play_chess.py --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    # Adjust difficulty
    python scripts/play_chess.py --elo 800   # Easier
    python scripts/play_chess.py --elo 1600  # Harder
"""

import chess
import chess.svg
import torch
import argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


class ChessPlayer:
    """AI chess player using fine-tuned LLM."""

    def __init__(self, model_path="out-chess960-llama3", base_model="meta-llama/Llama-3.2-3B-Instruct"):
        """
        Load the fine-tuned chess model.

        Args:
            model_path: Path to fine-tuned LoRA weights
            base_model: Base model name
        """
        print(f"Loading chess model from {model_path}...")

        # Check if model exists
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}\n"
                f"Run training first: python scripts/finetune_chess_llama.py"
            )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        print("Loading base model (this may take a minute)...")
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        # Load LoRA weights
        print("Loading fine-tuned weights...")
        self.model = PeftModel.from_pretrained(base, model_path)
        self.model.eval()

        print("✓ Model loaded and ready!\n")

    def get_move(self, board, elo=1200, temperature=1.2, max_attempts=3):
        """
        Get next move from the model.

        Args:
            board: chess.Board object
            elo: Skill level (800-1600)
            temperature: Sampling temperature (higher = more creative/random)
            max_attempts: How many times to retry if move is illegal

        Returns:
            chess.Move object
        """
        # Get recent move history
        moves = [m.uci() for m in board.move_stack[-8:]]
        history = ' '.join(moves) if moves else "None"

        # Create prompt
        prompt = f"""You are a chess player rated {elo} ELO playing Chess960.

Current position (FEN): {board.fen()}
Recent moves: {history}

What is your next move? Respond with only the UCI move."""

        # Format for Llama 3
        text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

        # Try to get a valid move
        for attempt in range(max_attempts):
            # Tokenize
            inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Decode
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()

            # Extract UCI move (usually first 4-5 characters)
            move_str = response.split()[0][:5] if response else ""

            # Try to parse and validate
            try:
                move = chess.Move.from_uci(move_str)
                if move in board.legal_moves:
                    return move
                else:
                    print(f"  Attempt {attempt+1}: '{move_str}' is illegal")
            except:
                print(f"  Attempt {attempt+1}: '{move_str}' is invalid")

            # Adjust temperature for retry
            temperature *= 0.8

        # Fallback: random legal move
        print("  ⚠ Model failed to generate legal move, choosing randomly")
        import random
        return random.choice(list(board.legal_moves))


def play_interactive(player, elo=1200, player_color=chess.WHITE):
    """
    Play against the model interactively.

    Args:
        player: ChessPlayer instance
        elo: Model skill level
        player_color: chess.WHITE or chess.BLACK
    """
    board = chess.Board()

    print("=" * 70)
    print("Interactive Chess Game")
    print("=" * 70)
    print(f"You are playing as: {'White' if player_color == chess.WHITE else 'Black'}")
    print(f"Model skill level: {elo} ELO")
    print(f"\nEnter moves in UCI format (e.g., 'e2e4', 'g1f3')")
    print(f"Type 'quit' to exit, 'board' to show position\n")

    print(board)
    print()

    while not board.is_game_over():
        if board.turn == player_color:
            # Human move
            while True:
                move_str = input(f"Your move ({board.turn.name.lower()}): ").strip().lower()

                if move_str == 'quit':
                    print("Game ended by player.")
                    return

                if move_str == 'board':
                    print(board)
                    continue

                try:
                    move = chess.Move.from_uci(move_str)
                    if move in board.legal_moves:
                        board.push(move)
                        break
                    else:
                        print("Illegal move! Try again.")
                except:
                    print("Invalid move format! Use UCI (e.g., 'e2e4')")

        else:
            # Model move
            print(f"\nModel is thinking (ELO {elo})...")
            move = player.get_move(board, elo=elo, temperature=1.2)
            print(f"Model plays: {move.uci()}")
            board.push(move)

        # Show board after each move
        print()
        print(board)
        print()

    # Game over
    print("=" * 70)
    print("GAME OVER")
    print("=" * 70)
    outcome = board.outcome()
    if outcome:
        if outcome.winner is None:
            print("Result: Draw")
        elif outcome.winner == player_color:
            print("Result: You won!")
        else:
            print("Result: Model won!")
        print(f"Reason: {outcome.termination.name}")
    print(f"Final position: {board.fen()}")


def play_self_play(player, num_moves=50, white_elo=1200, black_elo=1200):
    """
    Watch the model play against itself.

    Args:
        player: ChessPlayer instance
        num_moves: Max number of full moves
        white_elo: White player skill level
        black_elo: Black player skill level
    """
    board = chess.Board()

    print("=" * 70)
    print("Self-Play Game")
    print("=" * 70)
    print(f"White ELO: {white_elo}")
    print(f"Black ELO: {black_elo}\n")

    print(board)
    print()

    move_count = 0
    while not board.is_game_over() and move_count < num_moves:
        # Select ELO based on side to move
        elo = white_elo if board.turn == chess.WHITE else black_elo

        # Get move
        move = player.get_move(board, elo=elo, temperature=1.3)

        # Display
        side = "White" if board.turn == chess.WHITE else "Black"
        print(f"{board.fullmove_number}. {side} ({elo} ELO): {move.uci()}")

        board.push(move)

        if board.turn == chess.WHITE:
            move_count += 1

    # Final position
    print()
    print(board)
    print()

    # Result
    print("=" * 70)
    if board.is_game_over():
        print("GAME OVER")
        outcome = board.outcome()
        if outcome:
            if outcome.winner is None:
                print("Result: Draw")
            elif outcome.winner == chess.WHITE:
                print("Result: White won")
            else:
                print("Result: Black won")
            print(f"Reason: {outcome.termination.name}")
    else:
        print(f"STOPPED AFTER {num_moves} MOVES")

    print(f"Final FEN: {board.fen()}")
    print("=" * 70)


def test_position(player, fen, elo=1200, num_suggestions=3):
    """
    Test model on a specific position.

    Args:
        player: ChessPlayer instance
        fen: FEN string of position
        elo: Skill level
        num_suggestions: How many move suggestions to generate
    """
    try:
        board = chess.Board(fen)
    except:
        print(f"Invalid FEN: {fen}")
        return

    print("=" * 70)
    print("Position Analysis")
    print("=" * 70)
    print(f"FEN: {fen}")
    print(f"To move: {board.turn.name}")
    print()
    print(board)
    print()

    print(f"Generating {num_suggestions} move suggestions (ELO {elo})...")
    print()

    moves_seen = set()
    for i in range(num_suggestions * 3):  # Try more times to get variety
        if len(moves_seen) >= num_suggestions:
            break

        move = player.get_move(board, elo=elo, temperature=1.5)
        if move.uci() not in moves_seen:
            moves_seen.add(move.uci())
            print(f"{len(moves_seen)}. {move.uci()} ({move.san(board)})")


def main():
    parser = argparse.ArgumentParser(description="Play chess with fine-tuned model")

    parser.add_argument(
        "--model",
        default="out-chess960-llama3",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--elo",
        type=int,
        default=1200,
        help="Model skill level (800-1600)"
    )
    parser.add_argument(
        "--self-play",
        action="store_true",
        help="Watch model play against itself"
    )
    parser.add_argument(
        "--fen",
        type=str,
        help="Test specific position (FEN string)"
    )
    parser.add_argument(
        "--color",
        choices=["white", "black"],
        default="white",
        help="Your color in interactive mode"
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=50,
        help="Max moves in self-play mode"
    )

    args = parser.parse_args()

    # Load model
    try:
        player = ChessPlayer(model_path=args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Run appropriate mode
    if args.fen:
        # Test specific position
        test_position(player, args.fen, elo=args.elo)

    elif args.self_play:
        # Self-play mode
        play_self_play(player, num_moves=args.max_moves, white_elo=args.elo, black_elo=args.elo)

    else:
        # Interactive play
        player_color = chess.WHITE if args.color == "white" else chess.BLACK
        play_interactive(player, elo=args.elo, player_color=player_color)


if __name__ == "__main__":
    main()
