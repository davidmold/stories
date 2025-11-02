# HuggingFace Authentication Guide

## Why You Need This

Llama models (including Llama 3.2 3B) require HuggingFace authentication to download. This is a one-time setup.

---

## Quick Setup (Recommended)

### Step 1: Get Your Token

1. Go to: https://huggingface.co/settings/tokens
2. Click "New token"
3. Give it a name (e.g., "chess-training")
4. Select "Read" access
5. Click "Generate"
6. **Copy the token** (starts with `hf_...`)

### Step 2: Login

```bash
# Install HuggingFace CLI (if needed)
pip install huggingface-hub

# Login (one-time)
huggingface-cli login
```

Paste your token when prompted.

**That's it!** Your credentials are saved permanently.

---

## Verify Login

```bash
# Check if logged in
huggingface-cli whoami
```

Should show your username.

---

## Alternative: Login via Script

If you don't want to use the CLI, the training script will prompt you:

```bash
python scripts/finetune_chess_llama.py

# Script will detect no login and prompt:
# Enter your HuggingFace token (or 'exit' to quit):
```

Enter your token and it will save for future use.

---

## Accept Llama License

**Important:** You also need to accept the Llama 3.2 license:

1. Go to: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
2. Click "Agree and access repository"
3. Fill out the form (just name/email)
4. Wait for approval (usually instant)

**Once approved, you can download Llama models!**

---

## Troubleshooting

### Error: "401 Unauthorized"

**Cause:** Not logged in or license not accepted

**Fix:**
1. Run: `huggingface-cli login`
2. Accept license at: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct

### Error: "403 Forbidden"

**Cause:** Llama license not accepted

**Fix:** Accept license at the model page (see above)

### Token Not Saving

**Cause:** Permission issues

**Fix:**
```bash
# Check token file exists
ls -la ~/.cache/huggingface/token

# If missing, login again
huggingface-cli login
```

---

## Using Alternative Models

If you can't access Llama 3.2, use TinyLlama instead (no auth required):

In `finetune_chess_llama.py`, change:

```python
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # No auth needed
```

TinyLlama is:
- ✅ Smaller (1.1B vs 3B)
- ✅ No authentication required
- ✅ Faster training
- ⚠️ Slightly lower quality

---

## Summary

**One-time setup:**
```bash
# 1. Get token from https://huggingface.co/settings/tokens
# 2. Login
huggingface-cli login
# 3. Accept Llama license at model page
# 4. Run training!
python scripts/finetune_chess_llama.py
```

**Total time:** 2 minutes
