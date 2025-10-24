#!/usr/bin/env python3
"""
Combine large corpus into training file.
Cleans Gutenberg headers/footers and creates single training file.
"""

import os
import re
from pathlib import Path

def clean_gutenberg_text(text):
    """Remove Project Gutenberg boilerplate."""
    start_markers = [
        r'\*\*\* START OF THIS PROJECT GUTENBERG',
        r'\*\*\* START OF THE PROJECT GUTENBERG',
    ]
    
    for marker in start_markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            text = text[match.end():]
            newline_pos = text.find('\n')
            if newline_pos != -1:
                text = text[newline_pos + 1:]
            break
    
    end_markers = [
        r'\*\*\* END OF THIS PROJECT GUTENBERG',
        r'\*\*\* END OF THE PROJECT GUTENBERG',
    ]
    
    for marker in end_markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            text = text[:match.start()]
            break
    
    # Clean excessive whitespace
    text = re.sub(r'\n\n\n+', '\n\n', text)
    return text.strip()

def main():
    print("="*80)
    print("COMBINING LARGE CORPUS")
    print("="*80)
    
    corpus_dir = Path('large_corpus')
    if not corpus_dir.exists():
        print("Error: large_corpus directory not found!")
        print("Run: bash download_large_corpus.sh first")
        return
    
    combined_text = []
    total_chars = 0
    book_count = 0
    
    print("\nProcessing books...")
    for book_file in sorted(corpus_dir.glob("*.txt")):
        with open(book_file, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
            cleaned = clean_gutenberg_text(text)
            
            if len(cleaned) > 1000:  # Only substantial content
                combined_text.append(cleaned)
                total_chars += len(cleaned)
                book_count += 1
                print(f"  ✓ {book_file.name:<50} {len(cleaned):>10,} chars")
            else:
                print(f"  ✗ {book_file.name:<50} (too short, skipped)")
    
    # Combine with separators
    final_text = "\n\n=== END OF BOOK ===\n\n".join(combined_text)
    
    # Write output
    output_dir = Path('data/large_corpus')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'combined_corpus.txt'
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(final_text)
    
    print("\n" + "="*80)
    print("COMBINING COMPLETE!")
    print("="*80)
    print(f"Total books: {book_count}")
    print(f"Total characters: {total_chars:,}")
    print(f"Total size: {total_chars / (1024*1024):.2f} MB")
    print(f"Estimated tokens: ~{total_chars // 5:,}")
    print(f"\nOutput: {output_path}")
    print("\nNext step:")
    print("  cd data/large_corpus")
    print("  python ../public_domain_stories/prepare.py")
    print("  (modify path in prepare.py to read combined_corpus.txt)")
    print("="*80)

if __name__ == '__main__':
    main()
