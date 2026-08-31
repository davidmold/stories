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

    def __init__(self, model_path="out-chess-standard-llama3", base_model="meta-llama/Llama-3.2-3B-Instruct"):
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

    def get_move_from_choices(self, board, elo=1200, temperature=0.8, max_choices=20):
        """
        Get move by scoring legal moves with the model's predicted probabilities.
        This guarantees 100% legal moves while using the model's learned preferences.

        Args:
            board: chess.Board object
            elo: Skill level (800-1600)
            temperature: Sampling temperature (higher = more random)
            max_choices: Maximum number of legal moves to evaluate

        Returns:
            chess.Move object
        """
        # Get all legal moves
        legal_moves = list(board.legal_moves)

        # Limit to max_choices if needed
        if len(legal_moves) > max_choices:
            import random
            legal_moves = random.sample(legal_moves, max_choices)

        print(f"  Scoring {len(legal_moves)} legal moves...")

        # Get recent move history
        moves = [m.uci() for m in board.move_stack[-8:]]
        history = ' '.join(moves) if moves else "None"

        # Create prompt (same as regular generation)
        prompt = f"""You are a chess player rated {elo} ELO playing Chess960.

Current position (FEN): {board.fen()}
Recent moves: {history}

What is your next move? Respond with only the UCI move."""

        # Format for Llama 3
        text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

        # Tokenize prompt
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        # Score each legal move by computing its log probability
        move_scores = []
        with torch.no_grad():
            for move in legal_moves:
                # Tokenize the move
                move_text = text + move.uci()
                move_inputs = self.tokenizer(move_text, return_tensors="pt").to(self.model.device)

                # Get logits for this sequence
                outputs = self.model(**move_inputs)
                logits = outputs.logits

                # Calculate log probability for the move tokens
                move_token_ids = move_inputs['input_ids'][0, inputs['input_ids'].shape[1]:]
                log_probs = torch.nn.functional.log_softmax(logits[0], dim=-1)

                # Sum log probs for the move tokens
                score = 0.0
                for i, token_id in enumerate(move_token_ids):
                    if inputs['input_ids'].shape[1] + i < logits.shape[1]:
                        score += log_probs[inputs['input_ids'].shape[1] + i - 1, token_id].item()

                move_scores.append((move, score))

        # Sort by score (highest first)
        move_scores.sort(key=lambda x: x[1], reverse=True)

        # Apply temperature-based sampling
        if temperature > 0:
            # Convert scores to probabilities with temperature
            scores = torch.tensor([score for _, score in move_scores])
            scores = scores / temperature
            probs = torch.nn.functional.softmax(scores, dim=0)

            # Sample from the distribution
            import random
            rand_val = random.random()
            cumsum = 0.0
            for i, prob in enumerate(probs):
                cumsum += prob.item()
                if rand_val <= cumsum:
                    selected_move, selected_score = move_scores[i]
                    print(f"  ✓ Selected: {selected_move.uci()} (score: {selected_score:.2f}, rank: {i+1}/{len(legal_moves)})")
                    return selected_move

        # Fallback: return highest scoring move
        selected_move, selected_score = move_scores[0]
        print(f"  ✓ Selected: {selected_move.uci()} (score: {selected_score:.2f})")
        return selected_move

    def get_move(self, board, elo=1200, temperature=0.8, num_candidates=10):
        """
        Get next move from the model by generating multiple candidates.

        Args:
            board: chess.Board object
            elo: Skill level (800-1600)
            temperature: Sampling temperature (higher = more creative/random)
            num_candidates: Number of candidate moves to generate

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

        # Tokenize once
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        # Generate multiple candidate moves at once
        print(f"  Generating {num_candidates} candidate moves...")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=8,
                temperature=temperature,
                do_sample=True,  # Must sample to get diversity
                top_p=0.95,  # Slightly higher for more diversity
                top_k=100,  # Sample from more candidates
                num_return_sequences=num_candidates,  # Generate multiple candidates
                num_beams=1,  # Disable beam search (causes repetition)
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.2,  # Penalize repetition
            )

        # Try each candidate in order
        candidates_tried = []
        for i, output in enumerate(outputs):
            # Decode this candidate
            response = self.tokenizer.decode(
                output[inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()

            # Extract UCI move
            move_str = ""
            for char in response:
                if char.isalnum():
                    move_str += char
                    if len(move_str) >= 5:  # UCI moves are 4-5 chars max
                        break
                elif move_str:  # Hit non-alphanumeric after starting the move
                    break

            candidates_tried.append(move_str)

            # Try to parse and validate
            try:
                move = chess.Move.from_uci(move_str)
                if move in board.legal_moves:
                    print(f"  ✓ Found legal move '{move_str}' (candidate {i+1}/{num_candidates})")
                    print(f"    Candidates tried: {candidates_tried}")
                    return move
            except:
                pass  # Try next candidate

        # None of the candidates were legal - use choice-based selection
        print(f"  ✗ All {num_candidates} candidates were illegal: {candidates_tried}")
        print("  ⚠ Falling back to choice-based selection")
        return self.get_move_from_choices(board, elo, temperature)


def play_interactive(player, elo=1200, player_color=chess.WHITE, output_file=None):
    """
    Play against the model interactively.

    Args:
        player: ChessPlayer instance
        elo: Model skill level
        player_color: chess.WHITE or chess.BLACK
        output_file: Optional file path to save moves in PGN+FEN format
    """
    board = chess.Board()

    # Open output file if specified
    f_out = None
    if output_file:
        f_out = open(output_file, 'w')
        print(f"Game moves will be saved to: {output_file}")

    print("=" * 70)
    print("Interactive Chess Game")
    print("=" * 70)
    print(f"You are playing as: {'White' if player_color == chess.WHITE else 'Black'}")
    print(f"Model skill level: {elo} ELO")
    print(f"\nEnter moves in PGN/SAN format (e.g., 'e4', 'Nf3', 'O-O') or UCI (e.g., 'e2e4')")
    print(f"Type 'quit' to exit, 'board' to show position\n")

    print(board)
    print()

    while not board.is_game_over():
        if board.turn == player_color:
            # Human move
            while True:
                side = "white" if board.turn else "black"
                move_str = input(f"Your move ({side}): ").strip()

                if move_str.lower() == 'quit':
                    print("Game ended by player.")
                    if f_out:
                        f_out.close()
                    return

                if move_str.lower() == 'board':
                    print(board)
                    continue

                # Try to parse as SAN first, then UCI
                move = None
                try:
                    # Try SAN (PGN format)
                    move = board.parse_san(move_str)
                except:
                    try:
                        # Try UCI format
                        move = chess.Move.from_uci(move_str.lower())
                    except:
                        pass

                if move and move in board.legal_moves:
                    san_notation = board.san(move)
                    board.push(move)

                    # Write to file
                    if f_out:
                        f_out.write(f"{san_notation}\n")
                        f_out.write(f"{board.fen()}\n\n")
                        f_out.flush()

                    break
                else:
                    print("Illegal move! Try again. Use PGN (e.g., 'e4', 'Nf3') or UCI (e.g., 'e2e4')")

        else:
            # Model move
            print(f"\nModel is thinking (ELO {elo})...")
            move = player.get_move(board, elo=elo, temperature=1.2)
            print(f"Model plays: {move.uci()}")
            san_notation = board.san(move)
            board.push(move)

            # Write to file
            if f_out:
                f_out.write(f"{san_notation}\n")
                f_out.write(f"{board.fen()}\n\n")
                f_out.flush()

        # Show board after each move
        print()
        print(board)
        print()
        print(f"FEN: {board.fen()}")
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

    if f_out:
        f_out.close()
        print(f"\nGame saved to: {output_file}")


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
    side_to_move = "White" if board.turn else "Black"
    print(f"To move: {side_to_move}")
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
        default="out-chess-standard-llama3",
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
    parser.add_argument(
        "--output",
        type=str,
        help="Output file to save moves in PGN+FEN format"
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
        play_interactive(player, elo=args.elo, player_color=player_color, output_file=args.output)


if __name__ == "__main__":
    main()
