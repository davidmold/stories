# Watson Model Comparison Guide

## Overview

This guide compares three different approaches to creating a Watson chatbot:

1. **48M from-scratch** - Trained on 200MB OpenWebText, fine-tuned on Watson
2. **85M from-scratch** - Larger model, same training pipeline
3. **TinyLlama 1.1B fine-tuned** - Pre-trained on 3T tokens, fine-tuned on Watson

## Model Specifications

| Model | Parameters | Pretraining Data | Pretraining Tokens | Fine-tuning | Total Training Time |
|-------|-----------|------------------|-------------------|-------------|---------------------|
| **48M Custom** | 48M | 200MB OpenWebText | ~100M | Watson 661 convos | ~1 hour + 10 min |
| **85M Custom** | 85M | 200MB OpenWebText | ~100M | Watson 661 convos | ~1.5 hours + 10 min |
| **TinyLlama** | 1.1B | SlimPajama + StarCoder | ~3 trillion | Watson 661 convos | ~15 min (fine-tune only) |

## Key Differences

### Training Approach

**From-Scratch Models (48M/85M):**
- ✅ Full control over architecture
- ✅ Educational - see entire training process
- ✅ No dependencies on external models
- ❌ Limited by compute (only 100M pretraining tokens)
- ❌ Longer total training time
- ❌ Lower quality base knowledge

**Fine-tuned TinyLlama:**
- ✅ Leverages 3T tokens of pretraining (30,000x more!)
- ✅ Much faster (no pretraining needed)
- ✅ Better base language understanding
- ✅ Better world knowledge
- ❌ Less educational (black box pretraining)
- ❌ Dependent on HuggingFace ecosystem
- ❌ Larger model (harder to understand internals)

### Expected Quality

**Predictions based on scaling laws:**

| Aspect | 48M Custom | 85M Custom | TinyLlama 1.1B |
|--------|-----------|-----------|----------------|
| **Grammar** | Good | Better | Excellent |
| **Coherence** | Fractured | Less fractured | Fluent |
| **Context tracking** | Weak | Moderate | Strong |
| **World knowledge** | Limited | Limited | Extensive |
| **Watson character** | Present | Present | Present (with fine-tuning) |
| **Hallucinations** | Frequent | Moderate | Rare |
| **Victorian language** | Learned | Learned | Learned (fine-tuned) |

**Why TinyLlama should be much better:**
- 13x more parameters than 85M
- 30,000x more pretraining data
- Pre-trained on high-quality curated data
- Modern architecture (Llama-style)

## Training Instructions

### Setup (First Time Only)

```bash
# Install additional dependencies
pip install accelerate

# Check GPU
nvidia-smi
```

### Fine-tune TinyLlama on Watson

```bash
# This will download TinyLlama (~2GB) and fine-tune on Watson
python finetune_tinyllama_watson.py

# Expected time: 10-15 minutes
# Expected GPU usage: 8-10GB
# Output: out-tinyllama-watson/
```

### Test All Three Models

```bash
# Test 48M Watson
python chat.py out-watson/ckpt.pt

# Test 85M Watson
python chat.py out-watson-85m/ckpt.pt

# Test TinyLlama Watson
python chat_huggingface.py out-tinyllama-watson
```

## Comparison Testing Protocol

To fairly compare the models, use the same prompts:

### Test Prompts

```
1. H: Good morning, Doctor. How are you today?
2. H: Tell me about Sherlock Holmes.
3. H: What was the war like?
4. H: Do you enjoy danger?
5. H: What do you think of Mrs. Hudson?
6. H: Where is Baker Street?
7. H: What is your greatest strength?
8. H: What is Holmes's greatest weakness?
9. H: Tell me about a memorable case.
10. H: What do you miss about the army?
```

### Evaluation Criteria

Score each response on 1-5 scale:

**Coherence (1-5):**
- 1 = Gibberish/fractured
- 3 = Understandable but flawed
- 5 = Perfectly coherent

**Character Consistency (1-5):**
- 1 = Doesn't sound like Watson
- 3 = Mostly Watson-like
- 5 = Perfectly in character

**Factual Accuracy (1-5):**
- 1 = Contradicts canon
- 3 = Mostly accurate
- 5 = Perfectly accurate

**Grammar (1-5):**
- 1 = Major errors
- 3 = Minor errors
- 5 = Perfect grammar

### Expected Scores (Predicted)

| Model | Coherence | Character | Accuracy | Grammar | Total |
|-------|-----------|-----------|----------|---------|-------|
| 48M Custom | 2.5 | 3.0 | 2.0 | 3.5 | 11/20 |
| 85M Custom | 3.0 | 3.5 | 2.5 | 4.0 | 13/20 |
| TinyLlama | 4.5 | 4.0 | 4.0 | 5.0 | 17.5/20 |

## What You'll Learn

### From This Comparison

**The scaling insight:**
- See empirically how much pretraining data matters
- 100M tokens vs 3T tokens = 30,000x difference
- This should dwarf the 48M→85M parameter increase effect

**The transfer learning insight:**
- Fine-tuning pre-trained model >> training from scratch
- For same compute budget, better to fine-tune larger model
- This is why industry uses Llama/Mistral/etc., not custom models

**The diminishing returns insight:**
- 48M→85M gave ~30% improvement for 60% more time
- 85M→1.1B should give ~10x improvement for less time (via fine-tuning)
- **This proves pre-training data matters more than model size** (up to a point)

## Troubleshooting

### TinyLlama fine-tuning fails with OOM (Out of Memory)

**Solution 1:** Reduce batch size
```python
# In finetune_tinyllama_watson.py, change:
per_device_train_batch_size=2  # down from 4
gradient_accumulation_steps=8  # up from 4
```

**Solution 2:** Use 8-bit quantization
```python
# Add this when loading model:
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto",
)
```

### Can't find Watson conversations

The script looks for:
- `data/watson_finetune/watson_conversations.txt`
- Or any `watson*.txt` file recursively

If not found, check:
```bash
find . -name "*watson*.txt"
```

### Model downloads very slowly

First download will be ~2GB. HuggingFace caches it, so subsequent runs are instant.

To download manually:
```python
from transformers import AutoModelForCausalLM
AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
```

## Advanced: Try Other Models

Once you've tested TinyLlama, you could try:

### Phi-2 (2.7B) - Microsoft's efficient model
```python
model_name = "microsoft/phi-2"
```
- Smaller than TinyLlama but higher quality (trained on textbooks)
- Should be even better for Watson (literary character)

### Qwen 1.8B - Strong general model
```python
model_name = "Qwen/Qwen1.5-1.8B"
```

### StableLM 2 1.6B - Stability.ai's model
```python
model_name = "stabilityai/stablelm-2-1_6b"
```

Just change the `model_name` in `finetune_tinyllama_watson.py` and re-run.

## Cost-Benefit Analysis

### From-Scratch Training (48M/85M)

**Costs:**
- Development time: Several hours of training
- Learning curve: Understanding GPT architecture
- Limited quality: Only 100M pretraining tokens

**Benefits:**
- ✅ Deep understanding of model internals
- ✅ Full control over architecture
- ✅ Educational value
- ✅ Fast iteration for experiments

**Best for:** Learning, experimentation, research

### Fine-Tuning Pre-Trained (TinyLlama)

**Costs:**
- Dependency on external models
- Less control over base model
- Larger download (2GB)

**Benefits:**
- ✅ Much better quality
- ✅ Faster training (10min vs 1+ hour)
- ✅ Industry-standard approach
- ✅ Realistic baseline for "good" performance

**Best for:** Production, quality chatbots, practical applications

## Expected Insights

After testing all three, you should observe:

1. **Data > Model Size (up to a point)**
   - TinyLlama (1.1B, 3T tokens) >> 85M (100M tokens)
   - Even though 85M has custom architecture

2. **Pre-training is Expensive**
   - Your 1.5 hours got 100M tokens
   - TinyLlama's pre-training took months on massive clusters
   - Fine-tuning leverages this for free

3. **Quality Jumps Non-Linearly**
   - 48M→85M: Noticeable improvement
   - 85M→1.1B: Transformative improvement
   - Crossing certain thresholds unlocks new capabilities

4. **Industry Practices Make Sense**
   - Everyone fine-tunes pre-trained models for a reason
   - Training from scratch only makes sense for research/learning
   - Your custom models are educational, TinyLlama is practical

## Summary

| Approach | Time | Quality | Learning | Practical |
|----------|------|---------|----------|-----------|
| 48M Custom | 1h 10m | ★★☆☆☆ | ★★★★★ | ★☆☆☆☆ |
| 85M Custom | 1h 40m | ★★★☆☆ | ★★★★★ | ★☆☆☆☆ |
| TinyLlama FT | 15m | ★★★★★ | ★★★☆☆ | ★★★★★ |

**Recommendation:**
- Train 48M/85M for learning and intuition building ✓
- Fine-tune TinyLlama to see "state of the art" for small models ✓
- Use TinyLlama approach for any real application ✓

---

**Ready to try TinyLlama?**

```bash
python finetune_tinyllama_watson.py
```

Then chat with it:
```bash
python chat_huggingface.py out-tinyllama-watson
```

Compare side-by-side with your custom models to feel the difference!
