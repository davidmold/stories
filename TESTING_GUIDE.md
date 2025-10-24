# Testing True Comprehension vs Memorization

## Overview

We discovered that the original test had 93% overlap with training data - it was testing memorization, not comprehension. These new tools test actual understanding.

## 1. Novel Comprehension Test

Tests questions that are NOT in the training dataset to see if the model truly understands the books.

### Run it:
```bash
python test_real_comprehension.py out-stories-qa/ckpt.pt
```

### What it tests:
- **Inference**: Questions requiring reasoning (e.g., "What makes Alice change size?")
- **Character traits**: Understanding personalities (e.g., "Is the White Rabbit calm?")
- **Plot details**: Specific events (e.g., "Where do Darcy and Elizabeth first meet?")
- **Relationships**: Character connections (e.g., "Who does Jane love?")

### Expected results:
- **If model truly learned**: 60-80% accuracy (shows real understanding)
- **If model only memorized**: 20-40% accuracy (can't generalize)
- **Gap from memorization test**: Shows how much was rote learning vs comprehension

## 2. Concept Visualization

Creates t-SNE and PCA plots showing how the model groups different concepts internally.

### Requirements:
```bash
pip install scikit-learn matplotlib
```

### Run it:
```bash
python visualize_concepts.py out-stories-qa/ckpt.pt
```

### What it shows:
The script extracts the model's internal representations of:
- Characters from each book
- Places mentioned in stories
- Emotions and actions
- Concepts from different books

Then visualizes them in 2D space to see:
- Do Alice characters cluster together?
- Are Sherlock Holmes concepts distinct from Moby Dick?
- Do similar concepts (emotions, actions) group together?
- How well did the model learn distinct representations?

### Interpreting the plot:
**Good understanding:**
- Characters from same book are close together
- Different books form distinct clusters
- Similar concepts (emotions) group separately from characters

**Poor understanding:**
- Random scattering
- No clear clusters by book
- Overlapping unrelated concepts

### Output:
Saves `concept_visualization.png` with two plots:
- **t-SNE**: Better at showing local structure and clusters
- **PCA**: Shows major variance directions, more interpretable axes

## What This Tells Us

### Comparison:
1. **Old test (test_comprehension.py)**: 97% - but 93% were memorized questions
2. **New test (test_real_comprehension.py)**: ??% - shows true comprehension
3. **Visualization**: Shows if model has coherent internal representations

### The Truth About Your Model:
- If new test score ≈ old test score (90%+): Model truly learned!
- If new test score << old test score (30-50%): Mostly memorization
- Visualization will show if it has meaningful concept clusters

## Run Both Tests:

```bash
# Old test (memorization)
python test_comprehension.py out-stories-qa/ckpt.pt

# New test (comprehension)
python test_real_comprehension.py out-stories-qa/ckpt.pt

# Concept clustering
python visualize_concepts.py out-stories-qa/ckpt.pt
```

Then compare:
- Old score vs new score = memorization vs understanding
- Visualization = does model have semantic knowledge structure?

## Next Steps

Based on results:
1. **High new score + clear clusters**: Model works! Try password use case
2. **Low new score + messy clusters**: Need more/better training data
3. **Medium new score**: Add more books and retrain
