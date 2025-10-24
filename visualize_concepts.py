"""
Visualize how the model represents different concepts.
Creates t-SNE plots showing clustering of characters, places, objects, etc.
"""

import os
import sys
import re
import torch
import numpy as np
import tiktoken
from model import GPT, GPTConfig
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

def get_token_embedding(model, token_ids, device):
    """Get the model's representation of a token sequence."""
    with torch.no_grad():
        # Get token embeddings
        tok_emb = model.transformer.wte(token_ids)
        # Get positional embeddings
        pos = torch.arange(0, token_ids.size(1), dtype=torch.long, device=device)
        pos_emb = model.transformer.wpe(pos)
        # Combine
        x = tok_emb + pos_emb
        
        # Pass through transformer layers to get contextualized representation
        for block in model.transformer.h:
            x = block(x)
        x = model.transformer.ln_f(x)
        
        # Return mean of sequence (average pooling)
        return x.mean(dim=1).cpu().numpy()

def visualize_concepts(checkpoint_path):
    print(f"Loading model: {checkpoint_path}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = GPT(GPTConfig(**checkpoint['model_args']))
    state_dict = checkpoint['model']
    for k in list(state_dict.keys()):
        if k.startswith('_orig_mod.'):
            state_dict[k[10:]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval().to(device)

    # Use tiktoken
    print("Using tiktoken GPT-2 encoding...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s)

    # Concepts to visualize - organized by category
    concepts = {
        "Alice Characters": ["Alice", "Cheshire Cat", "White Rabbit", "Mad Hatter", "Queen of Hearts"],
        "Pride & Prejudice": ["Elizabeth", "Mr. Darcy", "Jane Bennet", "Mr. Bingley", "Wickham"],
        "Sherlock Holmes": ["Sherlock Holmes", "Watson", "Baker Street", "detective", "mystery"],
        "Moby Dick": ["Captain Ahab", "Moby Dick", "Ishmael", "Pequod", "whale"],
        "Frankenstein": ["Victor Frankenstein", "creature", "monster", "Frankenstein"],
        "Places": ["Wonderland", "London", "Paris", "Pemberley", "Baker Street"],
        "Emotions": ["happy", "sad", "angry", "love", "fear", "hate"],
        "Actions": ["walk", "run", "think", "speak", "die", "live"],
    }

    # Get embeddings for all concepts
    all_embeddings = []
    all_labels = []
    all_categories = []
    
    print("\nExtracting embeddings...")
    for category, words in concepts.items():
        print(f"  {category}...")
        for word in words:
            # Encode with tiktoken
            ids = encode(word)

            if not ids:
                print(f"    Warning: '{word}' produced no tokens, skipping")
                continue

            x = torch.tensor([ids], dtype=torch.long, device=device)

            # Get embedding
            embedding = get_token_embedding(model, x, device)
            all_embeddings.append(embedding[0])
            all_labels.append(word)
            all_categories.append(category)

    all_embeddings = np.array(all_embeddings)
    print(f"\nTotal concepts: {len(all_labels)}")
    print(f"Embedding dimension: {all_embeddings.shape[1]}")

    # Reduce to 2D using t-SNE
    print("\nReducing dimensions with t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_labels)-1))
    embeddings_2d = tsne.fit_transform(all_embeddings)

    # Also try PCA
    print("Reducing dimensions with PCA...")
    pca = PCA(n_components=2, random_state=42)
    embeddings_pca = pca.fit_transform(all_embeddings)

    # Create color map for categories
    unique_categories = list(set(all_categories))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_categories)))
    category_colors = {cat: colors[i] for i, cat in enumerate(unique_categories)}

    # Plot t-SNE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    # t-SNE plot
    for i, (label, category) in enumerate(zip(all_labels, all_categories)):
        ax1.scatter(embeddings_2d[i, 0], embeddings_2d[i, 1], 
                   c=[category_colors[category]], s=100, alpha=0.6)
        ax1.annotate(label, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                    fontsize=8, alpha=0.8)

    ax1.set_title('t-SNE: Concept Clustering in Model', fontsize=16)
    ax1.set_xlabel('t-SNE Component 1')
    ax1.set_ylabel('t-SNE Component 2')
    ax1.grid(True, alpha=0.3)

    # PCA plot
    for i, (label, category) in enumerate(zip(all_labels, all_categories)):
        ax2.scatter(embeddings_pca[i, 0], embeddings_pca[i, 1], 
                   c=[category_colors[category]], s=100, alpha=0.6)
        ax2.annotate(label, (embeddings_pca[i, 0], embeddings_pca[i, 1]), 
                    fontsize=8, alpha=0.8)

    ax2.set_title('PCA: Concept Clustering in Model', fontsize=16)
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax2.grid(True, alpha=0.3)

    # Create legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=category_colors[cat], 
                                 label=cat, markersize=10)
                      for cat in unique_categories]
    ax1.legend(handles=legend_elements, loc='best', fontsize=8)
    ax2.legend(handles=legend_elements, loc='best', fontsize=8)

    plt.tight_layout()
    
    # Save figure
    output_file = 'concept_visualization.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {output_file}")
    
    # Print some analysis
    print("\n" + "="*80)
    print("CONCEPT CLUSTERING ANALYSIS")
    print("="*80)
    print("\nWhat to look for:")
    print("  • Do characters from the same book cluster together?")
    print("  • Are similar concepts (emotions, actions) grouped?")
    print("  • Do places cluster separately from characters?")
    print("  • How well separated are different books?")
    print("\nIf the model truly learned the books:")
    print("  • Alice characters should cluster together")
    print("  • Sherlock Holmes concepts should be distinct")
    print("  • Generic words (emotions, actions) should be separate")
    print("="*80)

    return embeddings_2d, all_labels, all_categories

if __name__ == '__main__':
    # Check for required libraries
    try:
        import sklearn
        import matplotlib
    except ImportError:
        print("This script requires scikit-learn and matplotlib.")
        print("Install with: pip install scikit-learn matplotlib")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python visualize_concepts.py <checkpoint_path>")
        print("\nExamples:")
        print("  python visualize_concepts.py out-stories-40m/ckpt.pt")
        print("  python visualize_concepts.py out-stories-qa/ckpt.pt")
        sys.exit(1)

    checkpoint = sys.argv[1]

    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint not found: {checkpoint}")
        sys.exit(1)

    visualize_concepts(checkpoint)
