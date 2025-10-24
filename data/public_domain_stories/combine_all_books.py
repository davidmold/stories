#!/usr/bin/env python3
"""
Combine all books (original 8 + newly downloaded) into one training file.
"""

import os
import re
from pathlib import Path

def clean_gutenberg_text(text):
    """
    Remove Project Gutenberg header/footer and clean the text.
    """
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
            # Find the end of the line after the marker
            text = text[match.end():]
            # Skip to next newline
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
    print("COMBINING ALL BOOKS")
    print("="*80)
    print()
    
    # Get current directory
    base_dir = Path(__file__).parent
    
    # List of original books
    original_books = [
        "11_Alice_in_Wonderland.txt",
        "1342_Pride_and_Prejudice.txt",
        "1661_Sherlock_Holmes_Adventures.txt",
        "174_The_Picture_of_Dorian_Gray.txt",
        "2701_Moby_Dick.txt",
        "84_Frankenstein.txt",
        "98_A_Tale_of_Two_Cities.txt",
        "aesops_fables.txt",
        "valley_of_fear.txt",
        "his_last_bow.txt",
        "hound_baskervilles.txt",
        "memoirs_sherlock",
        "return_sherlock",
        "sign_of_four.txt",
        "study_in_scarlet.txt",
        "watson_conversations.txt"
    ]
    
    combined_text = []
    total_chars = 0
    book_count = 0
    
    # Add original books
    print("Adding original 8 books:")
    for book_file in original_books:
        book_path = base_dir / book_file
        if book_path.exists():
            with open(book_path, 'r', encoding='utf-8') as f:
                text = f.read()
                cleaned = clean_gutenberg_text(text)
                combined_text.append(cleaned)
                total_chars += len(cleaned)
                book_count += 1
                print(f"  ✓ {book_file:<50} {len(cleaned):>10,} chars")
    
    print()
    print("Adding newly downloaded books:")

    # Add all other .txt files in the current directory not in original_books
    new_books_found = 0
    for book_file in sorted(base_dir.glob("*.txt")):
        # Skip if it's in the original books list or is the combined file
        if book_file.name in original_books or book_file.name == "combined_stories.txt":
            continue

        with open(book_file, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
            cleaned = clean_gutenberg_text(text)
            if len(cleaned) > 1000:  # Only include if substantial content
                combined_text.append(cleaned)
                total_chars += len(cleaned)
                book_count += 1
                new_books_found += 1
                print(f"  ✓ {book_file.name:<50} {len(cleaned):>10,} chars")
            else:
                print(f"  ✗ {book_file.name:<50} (too short, skipped)")

    if new_books_found == 0:
        print("  No additional books found. Using only original books.")
    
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
    print(f"Total books combined: {book_count}")
    print(f"Total characters: {total_chars:,}")
    print(f"Total size: {total_chars / (1024*1024):.2f} MB")
    print(f"Estimated tokens: ~{total_chars // 5:,} tokens")
    print()
    print(f"Output file: {output_path}")
    print()
    print("Next step:")
    print("  python prepare.py")
    print("="*80)

if __name__ == '__main__':
    main()
