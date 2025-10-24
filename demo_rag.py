"""
Simple RAG (Retrieval-Augmented Generation) demo for your books.

This shows how a small model can answer questions accurately by:
1. Retrieving relevant passages from books
2. Giving model the passage + question together
3. Model just extracts answer (much easier than memorization!)
"""

import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

class SimpleBookRAG:
    """
    Simple RAG system using TF-IDF for retrieval.
    (In production, you'd use embeddings, but this works!)
    """
    
    def __init__(self, books_directory):
        """Load books and create retrieval index."""
        print("Loading books...")
        self.chunks = []
        self.chunk_sources = []
        
        # Load and chunk books
        for filename in os.listdir(books_directory):
            if filename.endswith('.txt'):
                filepath = os.path.join(books_directory, filename)
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                
                # Split into chunks (paragraphs)
                paragraphs = text.split('\n\n')
                for para in paragraphs:
                    if len(para.strip()) > 100:  # Only substantial paragraphs
                        self.chunks.append(para.strip())
                        self.chunk_sources.append(filename)
        
        print(f"Loaded {len(self.chunks)} chunks from {len(set(self.chunk_sources))} books")
        
        # Create TF-IDF index for retrieval
        print("Building search index...")
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunks)
        print("Ready!")
    
    def retrieve(self, query, top_k=3):
        """Retrieve most relevant chunks for a query."""
        # Convert query to vector
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarity with all chunks
        similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]
        
        # Get top-k most similar
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'text': self.chunks[idx],
                'source': self.chunk_sources[idx],
                'score': similarities[idx]
            })
        
        return results
    
    def answer_question(self, question, model=None):
        """
        Answer a question using RAG.
        
        If model is provided, uses it for generation.
        Otherwise, just shows the retrieval results (good for testing).
        """
        print(f"\nQuestion: {question}")
        print("-" * 80)
        
        # Step 1: Retrieve relevant passages
        results = self.retrieve(question, top_k=3)
        
        print("\nRetrieved passages:")
        for i, result in enumerate(results, 1):
            print(f"\n[Passage {i}] From: {result['source']} (score: {result['score']:.3f})")
            print(result['text'][:300] + "...")
        
        # Step 2: Construct prompt with context
        context = "\n\n".join([r['text'] for r in results])
        prompt = f"""Context from the books:
{context}

Question: {question}
Answer based on the context above:"""
        
        if model:
            # Step 3: Generate answer using your model
            # (You'd implement this with your GPT model)
            print("\n" + "="*80)
            print("PROMPT TO MODEL:")
            print("="*80)
            print(prompt[:500] + "...")
            print("\n[Model would generate answer here]")
            return prompt
        else:
            print("\n" + "="*80)
            print("WHAT YOU'D SEND TO MODEL:")
            print("="*80)
            print(prompt[:500] + "...")
            return prompt

def demo():
    """Demo the RAG system."""
    
    # Initialize RAG with your books
    books_dir = 'data/public_domain_stories'
    rag = SimpleBookRAG(books_dir)
    
    # Test questions
    test_questions = [
        "What does the White Rabbit carry?",
        "What instrument does Sherlock Holmes play?",
        "What is the name of Darcy's estate?",
        "What color is Moby Dick?",
        "Who creates the creature in Frankenstein?",
        "What are the two cities in A Tale of Two Cities?",
    ]
    
    print("\n" + "="*80)
    print("RAG DEMO - How it works")
    print("="*80)
    
    for question in test_questions:
        rag.answer_question(question)
        input("\nPress Enter for next question...")

if __name__ == '__main__':
    demo()
