"""
RAG integrated with your trained model.

This shows that even a small model can answer accurately when given context!
"""

import os
import sys
import re
import torch
import numpy as np
import tiktoken
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from model import GPT, GPTConfig

class BookRAGWithModel:
    """RAG system using your trained GPT model."""
    
    def __init__(self, books_directory, checkpoint_path, meta_path):
        # Load books
        print("Loading books...")
        self.chunks = []
        self.chunk_sources = []
        
        for filename in os.listdir(books_directory):
            if filename.endswith('.txt'):
                filepath = os.path.join(books_directory, filename)
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                
                paragraphs = text.split('\n\n')
                for para in paragraphs:
                    if len(para.strip()) > 100:
                        self.chunks.append(para.strip())
                        self.chunk_sources.append(filename)
        
        print(f"Loaded {len(self.chunks)} chunks")
        
        # Create search index
        print("Building search index...")
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunks)
        
        # Load your model
        print(f"Loading model from {checkpoint_path}...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model = GPT(GPTConfig(**checkpoint['model_args']))
        state_dict = checkpoint['model']
        for k in list(state_dict.keys()):
            if k.startswith('_orig_mod.'):
                state_dict[k[10:]] = state_dict.pop(k)
        self.model.load_state_dict(state_dict)
        self.model.eval().to(self.device)

        # Setup tiktoken
        print("Using tiktoken GPT-2 encoding...")
        enc = tiktoken.get_encoding("gpt2")
        self.encode = lambda s: enc.encode(s)
        self.decode = lambda l: enc.decode(l)

        print("Ready!\n")
    
    def retrieve(self, query, top_k=2):
        """Get most relevant passages."""
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'text': self.chunks[idx][:500],  # First 500 chars
                'source': self.chunk_sources[idx],
                'score': similarities[idx]
            })
        return results
    
    def answer_with_rag(self, question):
        """Answer using RAG."""
        print(f"\nQuestion: {question}")
        print("="*80)
        
        # Retrieve context
        results = self.retrieve(question, top_k=2)
        
        print("\nRetrieved context:")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['source']}: {r['text'][:100]}...")
        
        # Build prompt with context
        context = " ".join([r['text'] for r in results])
        
        # Format as instruction (model has seen Q&A format)
        prompt = f"Context: {context}\n\nQ: {question}\nA:"
        
        print(f"\n{'-'*80}")
        print(f"Prompt to model: {prompt[:200]}...")
        print(f"{'-'*80}\n")
        
        # Generate
        ids = self.encode(prompt)

        # Truncate if too long
        if len(ids) > 200:
            ids = ids[-200:]

        x = torch.tensor([ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            y = self.model.generate(x, max_new_tokens=100, temperature=0.7)

        answer = self.decode(y[0, len(ids):].tolist())
        answer = answer.split('\n')[0].split('Q:')[0].strip()
        
        print(f"Answer WITH RAG: {answer}")
        return answer
    
    def answer_without_rag(self, question):
        """Answer WITHOUT RAG (for comparison)."""
        prompt = f"Q: {question}\nA:"

        ids = self.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            y = self.model.generate(x, max_new_tokens=100, temperature=0.7)

        answer = self.decode(y[0, len(ids):].tolist())
        answer = answer.split('\n')[0].split('Q:')[0].strip()
        
        print(f"Answer WITHOUT RAG: {answer}")
        return answer
    
    def compare(self, question):
        """Compare with and without RAG."""
        print("\n" + "="*80)
        print(f"COMPARING: {question}")
        print("="*80)
        
        # Without RAG
        print("\n[1] WITHOUT RAG (just model memory):")
        self.answer_without_rag(question)
        
        # With RAG  
        print("\n[2] WITH RAG (context + model):")
        self.answer_with_rag(question)
        print()

def main():
    if len(sys.argv) < 2:
        print("Usage: python rag_with_model.py <checkpoint_path>")
        print("\nExample:")
        print("  python rag_with_model.py out-stories-qa/ckpt.pt")
        sys.exit(1)
    
    checkpoint = sys.argv[1]
    books_dir = 'data/public_domain_stories'
    meta = 'data/public_domain_stories/meta.pkl'
    
    # Initialize RAG system
    rag = BookRAGWithModel(books_dir, checkpoint, meta)
    
    # Test questions the model got wrong before
    print("\n" + "="*80)
    print("TESTING RAG vs NO-RAG")
    print("="*80)
    print("These are questions the model struggled with in the comprehension test.")
    print("Let's see if RAG helps!\n")
    
    difficult_questions = [
        "What does the White Rabbit carry?",
        "Where does Alice's story begin?",
        "What game does the Queen play?",
        "What instrument does Sherlock Holmes play?",
        "Who paints Dorian's portrait?",
        "What happens to the Pequod?",
    ]
    
    for question in difficult_questions:
        rag.compare(question)
        input("Press Enter for next question...")

if __name__ == '__main__':
    main()
