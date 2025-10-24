#!/usr/bin/env python3
"""
Combine only curated books (25 total) to avoid memory issues.
This creates a balanced dataset of ~15-18 MB with manageable vocabulary.
"""

import os
import re
from pathlib import Path

def clean_gutenberg_text(text):
    """Remove Project Gutenberg header/footer and clean the text."""
    # Remove everything before "START OF THE PROJECT GUTENBERG"
    start_markers = [
        r'\*\*\* START OF THIS PROJECT GUTENBERG',
        r'\*\*\* START OF THE PROJECT GUTENBERG',
        r'START OF THIS PROJECT GUTENBERG',
        r'START OF THE PROJECT GUTENBERG',
    ]

    for marker in start_markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            text = text[match.end():]
            newline_pos = text.find('\n')
            if newline_pos != -1:
                text = text[newline_pos + 1:]
            break

    # Remove everything after "END OF THE PROJECT GUTENBERG"
    end_markers = [
        r'\*\*\* END OF THIS PROJECT GUTENBERG',
        r'\*\*\* END OF THE PROJECT GUTENBERG',
        r'END OF THIS PROJECT GUTENBERG',
        r'END OF THE PROJECT GUTENBERG',
    ]

    for marker in end_markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            text = text[:match.start()]
            break

    # Clean up excessive whitespace
    text = re.sub(r'\n\n\n+', '\n\n', text)
    text = text.strip()

    return text

def main():
    print("="*80)
    print("COMBINING CURATED BOOKS (25 Selected Classics)")
    print("="*80)
    print()

    # Get current directory
    base_dir = Path(__file__).parent

    # Read curated book list
    curated_list_file = base_dir / "curated_books_list.txt"
    curated_books = []

    with open(curated_list_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if line and not line.startswith('#'):
                curated_books.append(line)

    print(f"Loading {len(curated_books)} curated books...")
    print()

    combined_text = []
    total_chars = 0
    book_count = 0
    missing_books = []

    for book_file in curated_books:
        book_path = base_dir / book_file

        if not book_path.exists():
            missing_books.append(book_file)
            print(f"  ✗ {book_file:<50} (NOT FOUND)")
            continue

        with open(book_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
            cleaned = clean_gutenberg_text(text)

            if len(cleaned) > 1000:  # Only include if substantial content
                combined_text.append(cleaned)
                total_chars += len(cleaned)
                book_count += 1
                print(f"  ✓ {book_file:<50} {len(cleaned):>10,} chars")
            else:
                print(f"  ✗ {book_file:<50} (too short, skipped)")

    # Combine all texts with separators
    final_text = "\n\n=== END OF BOOK ===\n\n".join(combined_text)

    # Write to combined file
    output_path = base_dir / "combined_stories.txt"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(final_text)

    print()
    print("="*80)
    print("COMBINING COMPLETE!")
    print("="*80)
    print(f"Total books combined: {book_count}/{len(curated_books)}")

    if missing_books:
        print(f"Missing books: {len(missing_books)}")
        for book in missing_books:
            print(f"  - {book}")

    print()
    print(f"Total characters: {total_chars:,}")
    print(f"Total size: {total_chars / (1024*1024):.2f} MB")
    print(f"Estimated tokens: ~{total_chars // 5:,} tokens")
    print(f"Estimated vocab: ~60,000-70,000 (manageable for 16GB GPU)")
    print()
    print(f"Output file: {output_path}")
    print()
    print("Next step:")
    print("  python prepare.py")
    print()
    print("This should result in:")
    print("  - Vocab size: ~60,000-70,000 (vs 136,000 before)")
    print("  - GPU memory: ~8-10 GB (vs OOM before)")
    print("="*80)

if __name__ == '__main__':
    main()
