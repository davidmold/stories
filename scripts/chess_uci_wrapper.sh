#!/bin/bash
# UCI Engine wrapper for Windows GUI compatibility
# This ensures proper buffering and adds startup messages

cd /home/davidmold/projects/nanogpt/stories
source venv/bin/activate

# Use stdbuf to disable buffering (helps with Windows/WSL interaction)
exec stdbuf -i0 -o0 -e0 python scripts/chess_uci_engine.py --model out-chess960-llama3 "$@"
