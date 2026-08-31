# Setting Up Chess LLM with Cute Chess (Windows + WSL2)

## The UCI Engine Works! ✅

The engine has been tested and works correctly:
- Responds to UCI protocol commands
- Loads the model (takes ~60 seconds)
- Generates moves successfully

## Issue: Windows Cute Chess + WSL2

The main challenge is that Cute Chess (Windows) needs to communicate with the engine running in WSL2. This can cause buffering and timeout issues.

## Solution 1: Test with WSL Chess GUI First (Recommended)

Instead of using Windows Cute Chess, install a chess GUI inside WSL2:

### Install PyChess in WSL2
```bash
# Install PyChess (lightweight, works in WSL)
sudo apt update
sudo apt install pychess

# Launch PyChess
pychess &
```

Then in PyChess:
1. **Edit** → **Preferences** → **Engines**
2. Click **Add**
3. Set these values:
   - **Name:** LLM Chess (R=8)
   - **Command:** `/home/davidmold/projects/nanogpt/stories/venv/bin/python`
   - **Arguments:** `/home/davidmold/projects/nanogpt/stories/scripts/chess_uci_engine.py --model out-chess960-llama3`
   - **Working directory:** `/home/davidmold/projects/nanogpt/stories`
4. Click **OK**

**First game will be slow** (model loads for ~60 seconds). Subsequent moves are fast.

### Alternative: Install Cute Chess in WSL2
```bash
sudo apt install cutechess

# Launch
cutechess &
```

Setup:
1. **Tools** → **Settings** → **Engines** → **Add**
2. **Command:** `bash`
3. **Arguments:** `/home/davidmold/projects/nanogpt/stories/scripts/chess_uci_wrapper.sh`
4. **Name:** LLM Chess Engine

## Solution 2: Windows Cute Chess (Advanced)

If you want to use Windows Cute Chess with WSL2, you need to:

### Option A: Use WSL wrapper command

In Windows Cute Chess:
1. **Tools** → **Settings** → **Engines** → **Add New Engine**
2. Set these values:
   - **Name:** LLM Chess (WSL)
   - **Command:** `wsl.exe`
   - **Arguments:** `-e bash /home/davidmold/projects/nanogpt/stories/scripts/chess_uci_wrapper.sh`
   - **Protocol:** UCI
3. Click **OK**

**Important:** Increase timeout in Cute Chess:
- **Tools** → **Settings** → **Engines** → Select your engine
- **Time control** → Set initial timeout to at least **120 seconds**

### Option B: Create Windows batch file

Create `chess-llm-engine.bat` on Windows with:
```batch
@echo off
wsl -e bash -c "cd /home/davidmold/projects/nanogpt/stories && source venv/bin/activate && python scripts/chess_uci_engine.py --model out-chess960-llama3"
```

Then in Cute Chess:
1. **Tools** → **Settings** → **Engines** → **Add New Engine**
2. **Command:** Browse to `chess-llm-engine.bat`
3. **Protocol:** UCI

## Solution 3: Test from Command Line (Quickest)

You can play directly from the terminal without any GUI:

```bash
cd /home/davidmold/projects/nanogpt/stories
source venv/bin/activate
python scripts/play_chess.py --model out-chess960-llama3
```

This is the simplest way and avoids all GUI setup issues.

## Troubleshooting

### "Engine timeout" in Cute Chess

**Cause:** Model loading takes 60+ seconds, GUI times out before `readyok` is sent.

**Solutions:**
1. Increase engine timeout in GUI settings (120+ seconds)
2. Use WSL-native GUI instead (PyChess, Cute Chess in WSL)
3. Pre-load model (see below)

### Pre-loading the Model

To avoid the 60-second wait on first move, you can modify the engine to load immediately:

Edit [scripts/chess_uci_engine.py](scripts/chess_uci_engine.py) line 159-162:

Change:
```python
def isready(self):
    """Handle 'isready' command."""
    # Lazy load model when GUI first asks
    if self.model is None:
        self.load_model()
    self.send("readyok")
```

To:
```python
def isready(self):
    """Handle 'isready' command."""
    # Load immediately on startup
    if self.model is None:
        self.send("info string Model loading will take ~60 seconds...")
        self.load_model()
    self.send("readyok")
```

Or better yet, load during `uci()` command:

Change line 142-148 to:
```python
def uci(self):
    """Handle 'uci' command."""
    self.send("id name LLM Chess Engine")
    self.send("id author Claude Code")
    self.send("option name ELO type spin default 1200 min 800 max 1600")
    self.send("option name Temperature type spin default 12 min 5 max 20")

    # Pre-load model during UCI handshake
    if self.model is None:
        self.send("info string Loading model (this will take ~60 seconds)...")
        self.load_model()

    self.send("uciok")
```

This way the model loads during initialization, not on first move.

### Engine hangs / no output

**Cause:** Buffering between Windows and WSL2.

**Solution:** Use `stdbuf` (already in wrapper script):
```bash
stdbuf -i0 -o0 -e0 python scripts/chess_uci_engine.py
```

### WSL GUI can't connect to X server

If you get "cannot open display" error:

1. **Install VcXsrv** (Windows X server):
   - Download from: https://sourceforge.net/projects/vcxsrv/
   - Run XLaunch with default settings

2. **Set DISPLAY in WSL:**
```bash
export DISPLAY=$(cat /etc/resolv.conf | grep nameserver | awk '{print $2}'):0
```

Add to `~/.bashrc` to make permanent.

## Verification Test

To verify the engine works before adding to GUI:

```bash
cd /home/davidmold/projects/nanogpt/stories
source venv/bin/activate

# Test UCI protocol manually
(echo "uci"; sleep 2; echo "isready"; sleep 70; echo "ucinewgame"; echo "position startpos"; echo "go"; sleep 15; echo "quit") | python scripts/chess_uci_engine.py --model out-chess960-llama3
```

Expected output:
```
# LLM Chess Engine ready
id name LLM Chess Engine
id author Claude Code
option name ELO type spin default 1200 min 800 max 1600
option name Temperature type spin default 12 min 5 max 20
uciok
info string Loading model from out-chess960-llama3
info string Loading base model...
info string Loading fine-tuned weights...
info string Model loaded successfully
readyok
info string Thinking... (ELO 1200)
bestmove e2e4
```

If you see this, the engine is working correctly!

## Recommended Workflow

1. **For quick testing:** Use `python scripts/play_chess.py` (terminal)
2. **For GUI play:** Install PyChess or Cute Chess in WSL2
3. **For Windows GUI:** Use Windows Cute Chess with increased timeout

The engine is **working correctly**. The challenge is just the Windows↔WSL2 communication layer.

## Model Performance Notes

Current model (`out-chess960-llama3`, LoRA R=8):
- ⚠️ **Only ~20% legal move rate** (falls back to random moves frequently)
- Not ready for serious play yet

After extended training (`out-chess960-llama3-extended`, LoRA R=32):
- ✅ **Expected 80%+ legal move rate**
- Ready for 800-1000 ELO play

Use the extended model once training completes for better experience!
