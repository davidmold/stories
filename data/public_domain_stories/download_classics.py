#!/usr/bin/env python3
"""
Download 50+ classic novels from Project Gutenberg to expand training dataset.
This script downloads books, cleans them (removes Gutenberg headers/footers),
and saves them to the current directory.
"""

import urllib.request
import time
import re
import os
from pathlib import Path

# Collection of 50+ classic books from Project Gutenberg
BOOKS = [
    # Mystery & Detective (10 books)
    ("564", "moonstone.txt", "The Moonstone by Wilkie Collins"),
    ("583", "woman_in_white.txt", "The Woman in White by Wilkie Collins"),
    ("32", "complete_sherlock_1.txt", "The Complete Sherlock Holmes Vol 1"),
    ("2097", "sign_of_four_extra.txt", "The Sign of Four"),

    # Classic British Novels (15 books)
    ("1400", "great_expectations.txt", "Great Expectations by Charles Dickens"),
    ("730", "oliver_twist.txt", "Oliver Twist by Charles Dickens"),
    ("766", "david_copperfield.txt", "David Copperfield by Charles Dickens"),
    ("580", "hard_times.txt", "Hard Times by Charles Dickens"),
    ("158", "emma.txt", "Emma by Jane Austen"),
    ("161", "sense_and_sensibility.txt", "Sense and Sensibility by Jane Austen"),
    ("105", "persuasion.txt", "Persuasion by Jane Austen"),
    ("121", "northanger_abbey.txt", "Northanger Abbey by Jane Austen"),
    ("141", "mansfield_park.txt", "Mansfield Park by Jane Austen"),
    ("768", "wuthering_heights.txt", "Wuthering Heights by Emily Brontë"),
    ("1260", "jane_eyre.txt", "Jane Eyre by Charlotte Brontë"),
    ("1656", "little_dorrit.txt", "Little Dorrit by Charles Dickens"),
    ("967", "bleak_house.txt", "Bleak House by Charles Dickens"),
    ("821", "our_mutual_friend.txt", "Our Mutual Friend by Charles Dickens"),
    ("786", "dombey_and_son.txt", "Dombey and Son by Charles Dickens"),

    # Adventure & Action (12 books)
    ("120", "treasure_island.txt", "Treasure Island by Robert Louis Stevenson"),
    ("421", "kidnapped.txt", "Kidnapped by Robert Louis Stevenson"),
    ("1184", "count_of_monte_cristo.txt", "The Count of Monte Cristo by Alexandre Dumas"),
    ("1257", "three_musketeers.txt", "The Three Musketeers by Alexandre Dumas"),
    ("103", "around_world_80_days.txt", "Around the World in 80 Days by Jules Verne"),
    ("164", "twenty_thousand_leagues.txt", "Twenty Thousand Leagues Under the Sea by Jules Verne"),
    ("18857", "journey_center_earth.txt", "Journey to the Center of the Earth by Jules Verne"),
    ("521", "robinson_crusoe.txt", "Robinson Crusoe by Daniel Defoe"),
    ("76", "adventures_tom_sawyer.txt", "Adventures of Tom Sawyer by Mark Twain"),
    ("74", "adventures_huck_finn.txt", "Adventures of Huckleberry Finn by Mark Twain"),
    ("86", "prince_and_pauper.txt", "The Prince and the Pauper by Mark Twain"),
    ("245", "wizard_of_oz.txt", "The Wonderful Wizard of Oz by L. Frank Baum"),

    # Science Fiction & Fantasy (8 books)
    ("35", "time_machine.txt", "The Time Machine by H.G. Wells"),
    ("36", "war_of_worlds.txt", "The War of the Worlds by H.G. Wells"),
    ("5230", "invisible_man.txt", "The Invisible Man by H.G. Wells"),
    ("159", "island_doctor_moreau.txt", "The Island of Doctor Moreau by H.G. Wells"),
    ("62", "princess_of_mars.txt", "A Princess of Mars by Edgar Rice Burroughs"),
    ("78", "gods_of_mars.txt", "The Gods of Mars by Edgar Rice Burroughs"),
    ("139", "lost_world.txt", "The Lost World by Arthur Conan Doyle"),
    ("209", "first_men_moon.txt", "The First Men in the Moon by H.G. Wells"),

    # Children's Classics (7 books)
    ("16", "peter_pan.txt", "Peter Pan by J.M. Barrie"),
    ("113", "secret_garden.txt", "The Secret Garden by Frances Hodgson Burnett"),
    ("289", "wind_in_willows.txt", "The Wind in the Willows by Kenneth Grahame"),
    ("514", "little_women.txt", "Little Women by Louisa May Alcott"),
    ("37106", "little_men.txt", "Little Men by Louisa May Alcott"),
    ("203", "uncle_toms_cabin.txt", "Uncle Tom's Cabin by Harriet Beecher Stowe"),
    ("1155", "black_beauty.txt", "Black Beauty by Anna Sewell"),

    # Gothic & Horror (5 books)
    ("345", "dracula.txt", "Dracula by Bram Stoker"),
    ("43", "jekyll_hyde.txt", "Dr Jekyll and Mr Hyde by Robert Louis Stevenson"),
    ("41", "legend_sleepy_hollow.txt", "The Legend of Sleepy Hollow by Washington Irving"),
    ("25525", "turn_of_screw.txt", "The Turn of the Screw by Henry James"),
    ("932", "fall_house_usher.txt", "The Fall of the House of Usher by Edgar Allan Poe"),

    # American Classics (5 books)
    ("1232", "prince_and_pauper2.txt", "The Prince and the Pauper by Mark Twain"),
    ("45", "anne_of_green_gables.txt", "Anne of Green Gables by Lucy Maud Montgomery"),
    ("1661", "sherlock_extra.txt", "The Adventures of Sherlock Holmes"),
    ("1952", "yellow_wallpaper.txt", "The Yellow Wallpaper by Charlotte Perkins Gilman"),
    ("140", "scarlet_letter.txt", "The Scarlet Letter by Nathaniel Hawthorne"),

    # Russian Literature (3 books)
    ("2554", "crime_and_punishment.txt", "Crime and Punishment by Fyodor Dostoevsky"),
    ("2600", "war_and_peace.txt", "War and Peace by Leo Tolstoy"),
    ("1399", "anna_karenina.txt", "Anna Karenina by Leo Tolstoy"),
]

def clean_gutenberg_text(text):
    """Remove Project Gutenberg header and footer."""
    # Find start of actual content
    start_markers = [
        "*** START OF THIS PROJECT GUTENBERG",
        "*** START OF THE PROJECT GUTENBERG",
        "*END*THE SMALL PRINT",
    ]

    for marker in start_markers:
        if marker in text:
            text = text.split(marker, 1)[1]
            # Remove the rest of the header line
            text = text.split('\n', 1)[1] if '\n' in text else text
            break

    # Find end of actual content
    end_markers = [
        "*** END OF THIS PROJECT GUTENBERG",
        "*** END OF THE PROJECT GUTENBERG",
        "End of the Project Gutenberg",
        "End of Project Gutenberg",
    ]

    for marker in end_markers:
        if marker in text:
            text = text.split(marker, 1)[0]
            break

    # Clean up excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()

    return text

def download_book(book_id, filename, title):
    """Download a book from Project Gutenberg with fallback URLs."""
    if os.path.exists(filename):
        print(f"  ✓ Already exists: {filename}")
        return True

    # Try multiple URL patterns
    urls = [
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]

    for url in urls:
        try:
            print(f"  Trying: {url}")
            with urllib.request.urlopen(url, timeout=30) as response:
                text = response.read().decode('utf-8', errors='ignore')

            # Clean the text
            cleaned_text = clean_gutenberg_text(text)

            # Save to file
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)

            size_kb = len(cleaned_text) / 1024
            print(f"  ✓ Downloaded: {title} ({size_kb:.1f} KB)")
            return True

        except Exception as e:
            print(f"  ✗ Failed with this URL: {str(e)[:50]}")
            continue

    print(f"  ✗ Could not download: {title}")
    return False

def main():
    print("=" * 70)
    print("DOWNLOADING 50+ CLASSIC NOVELS FROM PROJECT GUTENBERG")
    print("=" * 70)
    print()
    print(f"Total books to download: {len(BOOKS)}")
    print("This will take several minutes...")
    print()

    successful = 0
    failed = []

    for i, (book_id, filename, title) in enumerate(BOOKS, 1):
        print(f"[{i}/{len(BOOKS)}] {title}")

        if download_book(book_id, filename, title):
            successful += 1
        else:
            failed.append(title)

        # Be nice to the server
        time.sleep(2)
        print()

    print("=" * 70)
    print("DOWNLOAD COMPLETE!")
    print("=" * 70)
    print()
    print(f"Successfully downloaded: {successful}/{len(BOOKS)} books")

    if failed:
        print(f"Failed to download {len(failed)} books:")
        for title in failed:
            print(f"  - {title}")

    # Calculate total size
    total_size = sum(os.path.getsize(f) for f in os.listdir('.') if f.endswith('.txt'))
    print(f"\nTotal size of new books: {total_size / (1024*1024):.1f} MB")
    print()
    print("Next steps:")
    print("1. These books will be combined with existing books")
    print("2. Run the combine script to update combined_stories.txt")
    print("3. Run prepare.py to regenerate train.bin/val.bin")

if __name__ == "__main__":
    main()
