#!/usr/bin/env python3
"""
UCI Chess Engine wrapper for fine-tuned LLM.

This allows your model to work with any UCI-compatible chess GUI:
- Arena Chess GUI
- Cute Chess
- PyChess
- Lichess (via browser extension)
- ChessBase
- etc.

Usage:
    # In your chess GUI, add this as an engine:
    python scripts/chess_uci_engine.py --model out-chess960-llama3
"""

import sys
import chess
import torch
import argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


class UCIChessEngine:
    """UCI-compatible chess engine using fine-tuned LLM."""

    def __init__(self, model_path, base_model="meta-llama/Llama-3.2-3B-Instruct"):
        self.model_path = model_path
        self.base_model = base_model
        self.model = None
        self.tokenizer = None
        self.board = chess.Board()
        self.default_elo = 1200

        # UCI options
        self.options = {
            "ELO": 1200,  # Skill level
            "Temperature": 1.2,  # Randomness
        }

    def load_model(self):
        """Load the chess model (lazy loading)."""
        if self.model is not None:
            return

        self.send("info string Loading model from " + self.model_path)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        self.send("info string Loading base model...")
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        # Load LoRA weights
        self.send("info string Loading fine-tuned weights...")
        self.model = PeftModel.from_pretrained(base, self.model_path)
        self.model.eval()

        self.send("info string Model loaded successfully")

    def send(self, message):
        """Send message to GUI."""
        print(message, flush=True)

    def get_move(self, max_attempts=3):
        """Get best move from model."""
        if self.model is None:
            self.load_model()

        elo = self.options["ELO"]
        temperature = self.options["Temperature"]

        # Get move history
        moves = [m.uci() for m in self.board.move_stack[-8:]]
        history = ' '.join(moves) if moves else "None"

        # Create prompt
        prompt = f"""You are a chess player rated {elo} ELO playing Chess960.

Current position (FEN): {self.board.fen()}
Recent moves: {history}

What is your next move? Respond with only the UCI move."""

        # Format for Llama 3
        text = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

        # Try to get a valid move
        for attempt in range(max_attempts):
            inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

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

            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()

            # Extract UCI move
            move_str = response.split()[0][:5] if response else ""

            try:
                move = chess.Move.from_uci(move_str)
                if move in self.board.legal_moves:
                    return move
                else:
                    self.send(f"info string Attempt {attempt+1}: Illegal move {move_str}")
            except:
                self.send(f"info string Attempt {attempt+1}: Invalid move {move_str}")

            temperature *= 0.8

        # Fallback: random legal move
        self.send("info string Model failed, choosing random move")
        import random
        return random.choice(list(self.board.legal_moves))

    def uci(self):
        """Handle 'uci' command."""
        self.send("id name LLM Chess Engine")
        self.send("id author Claude Code")
        self.send("option name ELO type spin default 1200 min 800 max 1600")
        self.send("option name Temperature type spin default 12 min 5 max 20")
        self.send("uciok")

    def setoption(self, name, value):
        """Handle 'setoption' command."""
        if name == "ELO":
            self.options["ELO"] = int(value)
        elif name == "Temperature":
            self.options["Temperature"] = int(value) / 10.0

    def isready(self):
        """Handle 'isready' command."""
        # Lazy load model when GUI first asks
        if self.model is None:
            self.load_model()
        self.send("readyok")

    def ucinewgame(self):
        """Handle 'ucinewgame' command."""
        self.board = chess.Board()

    def position(self, args):
        """Handle 'position' command."""
        if args[0] == "startpos":
            self.board = chess.Board()
            moves_idx = 2 if len(args) > 1 and args[1] == "moves" else 0
        elif args[0] == "fen":
            # Find where moves start
            moves_idx = 0
            for i, arg in enumerate(args):
                if arg == "moves":
                    moves_idx = i + 1
                    fen = " ".join(args[1:i])
                    break
            else:
                fen = " ".join(args[1:])
            self.board = chess.Board(fen)
        else:
            return

        # Apply moves
        if moves_idx > 0:
            for move_str in args[moves_idx:]:
                try:
                    move = chess.Move.from_uci(move_str)
                    self.board.push(move)
                except:
                    self.send(f"info string Invalid move: {move_str}")

    def go(self, args):
        """Handle 'go' command."""
        self.send(f"info string Thinking... (ELO {self.options['ELO']})")

        move = self.get_move()

        self.send(f"bestmove {move.uci()}")

    def run(self):
        """Main UCI loop."""
        self.send("# LLM Chess Engine ready")

        while True:
            try:
                line = input().strip()
                if not line:
                    continue

                parts = line.split()
                command = parts[0]

                if command == "uci":
                    self.uci()

                elif command == "isready":
                    self.isready()

                elif command == "ucinewgame":
                    self.ucinewgame()

                elif command == "position":
                    self.position(parts[1:])

                elif command == "go":
                    self.go(parts[1:])

                elif command == "setoption":
                    # setoption name ELO value 1200
                    if len(parts) >= 5 and parts[1] == "name" and parts[3] == "value":
                        self.setoption(parts[2], parts[4])

                elif command == "quit":
                    break

            except EOFError:
                break
            except Exception as e:
                self.send(f"info string Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="UCI Chess Engine using LLM")
    parser.add_argument(
        "--model",
        default="out-chess960-llama3-extended",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--base-model",
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Base model name"
    )

    args = parser.parse_args()

    # Check model exists
    if not Path(args.model).exists():
        print(f"Error: Model not found at {args.model}", file=sys.stderr)
        print("Run training first: python scripts/finetune_chess_llama.py", file=sys.stderr)
        sys.exit(1)

    # Create and run engine
    engine = UCIChessEngine(args.model, args.base_model)
    engine.run()


if __name__ == "__main__":
    main()
