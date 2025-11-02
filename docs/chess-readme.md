## Goal
To fine tune an existing LLM so it can play chess (and maybe explain its moves) on the level of an average, non-expert human.
I want to try tuning it on Chess960 games so that it does not just generate and learn a massive opening book, but plays
like a human from the first move.

I have some example data from lichess at
data/chess/lichess_db_chess960_rated_2023-05.pgn

We can easily get more of this kind of data, but maybe it would be best to just set up using this and see how it goes.


# A practical recipe

Primary dataset: Human Chess960 PGNs (prefer blitz/bullet/rapid; bin by rating). Keep tags: Variant=Chess960, TimeControl, WhiteElo/BlackElo, result.

Small regular-chess slice: Add ~10–30% human standard games (same rating band) so it generalizes back to classical chess without learning deep book.

Engine as labels, not players: Run a light Stockfish pass to compute per-move evals and best lines. Train multi-task:

Input: FEN (960-aware) + history + optional short comment

Outputs: next UCI move + eval (regression) + 1–2 PV moves + short natural-language rationale

Condition on weakness: Inject control tokens you can dial at inference:

<ELO:900>, <TIME:3+2> (and even <MOOD:aggressive> if you like)

Match human error distribution:

During training, add a small loss to align the centipawn-loss histogram to the target rating band

At inference, sample with temperature + a tiny “blunder knob” that occasionally chooses sub-optimal moves when eval swing < threshold

If you must add synthetic games:

Use Elo-capped engines: limit depth/nodes, add random eval noise, sample by softmax over -eval/τ, and forbid engine look-ahead beyond N plies in the opening

Mix them at <20% of the corpus; they should augment, not replace, human data

Metrics to check “human-like”

Centipawn loss distribution vs target Elo

Blunder rate (engine-defined) per 20 plies

Repetition/threefold frequency, premature attacks, and weird king walks—all higher in human weak play

Turing test: blind judges label games as human vs bot

Model notes

3B–8B instruct base + QLoRA is plenty

Tokenize to UCI, add a few special tokens, 4–8k context

Curriculum: start from midgame snippets, then whole games

Bottom line: train on human Chess960 to learn the right mistakes; use Stockfish only as a teacher for labels and to shape the error profile—not as a data generator.


# Chess960 specifics

960 starts add variance; aim for the Solid tier if you want convincing, book-free behavior in standard chess.

If pure human 960 data is scarce: keep ≥70–80% human 960, mix ≤20–30% standard human games (same Elo), and use engine evals only as labels (not as gameplay).

Training passes

1–2 epochs max (large corpora); more risks overfitting openings/tropes.

Curriculum: random single-positions → short sequences → full games.

Sanity checks

Match centipawn-loss distribution to target Elo

Monitor engine-agreement and blunder rate per 20 plies

Human Turing test on sample games

If you tell me your base model size and GPU budget, I’ll pin this to a tighter number.


## Using QLoRA on 16GB Nvidia RTC 5060 (if it can be tuned for this card we should do so)

What works on 16 GB

Model size: 3B–7B instruct bases (e.g., Llama-3.2-3B-Instruct, Mistral-7B-Instruct)

Method: 4-bit QLoRA (nf4) + gradient checkpointing + Flash-Attention

Seq len: 2k–4k

Batching: small per-device batch (1–2) + gradient accumulation to reach an effective 128–256 samples/step

Data scale: start with ~5–10M positions (pack sequences); stream the rest later

Recommended knobs

LoRA: r=16–32, alpha=16–32, dropout=0.05, target q_proj,k_proj,v_proj,o_proj,gate,up,down

Optimizer: paged AdamW (bitsandbytes)

LR schedule: cosine, lr≈2e-4, warmup 2%

Tokenization: predict UCI; add specials like <ELO:1200> <VAR:960>

Minimal TRL/QLoRA sketch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

base = "mistralai/Mistral-7B-Instruct-v0.3"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype="bfloat16",
                         bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(base, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")

lora = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
model = get_peft_model(model, lora)

ds = load_dataset("json", data_files={"train":"chess960.jsonl"})["train"]  # your (FEN,hist)->UCI samples

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=ds,
    args=SFTConfig(max_seq_length=2048, packing=True, per_device_train_batch_size=1,
                   gradient_accumulation_steps=64, learning_rate=2e-4, lr_scheduler_type="cosine",
                   warmup_ratio=0.02, bf16=True, logging_steps=50, save_steps=0)
)
trainer.train()
model.save_pretrained("chess960-humanlike-lora")

Practical tips

Pack positions (concatenate samples up to max_seq_length) for big throughput.

Balance phases: oversample mid/endgame positions; skip first 8–10 plies.

Humanize at inference: temperature 1.1–1.4, add a “blunder knob” that occasionally picks a sub-optimal move when eval swing < threshold.

Optional eval head: add a tiny regression head on engine centipawn scores (depth 8–10) to control mistake rate.

# Why think in positions

More samples per game: 60–100 labeled (FEN → next UCI) pairs vs one long PGN string

Cleaner signal: direct supervised target for the next move; less wasted loss on tags/notation

Balanced curriculum: you can oversample mid/late game where “humanness” shows

Best setup (hybrid)

70% single positions: (FEN, history_k, next_uci, eval, result, elo_band)

30% short windows: sliding context of last 4–12 plies to teach flow/repetition/endings

At inference you still autoregress: after each predicted UCI move, update the board and feed the new (FEN, recent history).

# Tiny extractor (Python)
import chess.pgn, chess
from pathlib import Path
import json

def samples_from_pgn(pgn_path, take_last_k=8):
    with open(pgn_path) as f:
        while (game := chess.pgn.read_game(f)):
            board = game.board()
            moves = list(game.mainline_moves())
            hist = []
            for ply, mv in enumerate(moves, 1):
                fen = board.fen()
                uci = mv.uci()
                yield {
                    "fen": fen,
                    "hist": hist[-take_last_k:],
                    "uci": uci,
                    "elo": int(game.headers.get("WhiteElo","1000"))
                }
                board.push(mv)
                hist.append(uci)

out = Path("chess960.jsonl").open("w")
for row in samples_from_pgn("chess960.pgn"):
    out.write(json.dumps(row) + "\n")
out.close()

Training tips

Predict UCI tokens (small vocab); add specials like <BOS> <EOG> <ELO:1000>.

Mix Chess960 human data + small slice of standard chess.

Optional heads: eval regression, “blunder bin” classification.

Inference “humanize”: set temperature > 1, and occasionally pick a sub-optimal move when Δeval < τ.