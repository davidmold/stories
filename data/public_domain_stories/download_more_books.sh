#!/bin/bash
# Download additional public domain books from Project Gutenberg
# This will expand your dataset from ~4.5MB to ~20-25MB

set -e

echo "======================================================================"
echo "DOWNLOADING PUBLIC DOMAIN BOOKS FROM PROJECT GUTENBERG"
echo "======================================================================"
echo ""
echo "This will download ~30 classic books to expand your training dataset."
echo "Estimated total size: ~20-25MB of text"
echo ""

# Create directory if it doesn't exist
mkdir -p additional_books
cd additional_books

# Counter for progress
count=0
total=30

download_book() {
    local book_id=$1
    local filename=$2
    local title=$3
    
    count=$((count + 1))
    echo "[$count/$total] Downloading: $title"
    
    # Try multiple mirror URLs in case one is down
    if wget -q -O "$filename" "https://www.gutenberg.org/files/$book_id/$book_id-0.txt" 2>/dev/null; then
        echo "  ✓ Downloaded successfully"
    elif wget -q -O "$filename" "https://www.gutenberg.org/cache/epub/$book_id/pg$book_id.txt" 2>/dev/null; then
        echo "  ✓ Downloaded successfully (mirror)"
    else
        echo "  ✗ Failed to download"
        rm -f "$filename"
    fi
}

# echo "=== MYSTERY & DETECTIVE ==="
# download_book "2852" "hound_of_baskervilles.txt" "The Hound of the Baskervilles"
# download_book "2097" "sign_of_four.txt" "The Sign of Four"
# download_book "244" "study_in_scarlet.txt" "A Study in Scarlet"
# download_book "564" "moonstone.txt" "The Moonstone"
# download_book "583" "woman_in_white.txt" "The Woman in White"

# echo ""
# echo "=== CLASSIC NOVELS ==="
# download_book "1400" "great_expectations.txt" "Great Expectations"
# download_book "730" "oliver_twist.txt" "Oliver Twist"
# download_book "158" "emma.txt" "Emma"
# download_book "161" "sense_and_sensibility.txt" "Sense and Sensibility"
# download_book "105" "persuasion.txt" "Persuasion"
# download_book "768" "wuthering_heights.txt" "Wuthering Heights"
# download_book "1260" "jane_eyre.txt" "Jane Eyre"

# echo ""
# echo "=== ADVENTURE & ACTION ==="
# download_book "120" "treasure_island.txt" "Treasure Island"
# download_book "421" "kidnapped.txt" "Kidnapped"
# download_book "1184" "count_of_monte_cristo.txt" "The Count of Monte Cristo"
# download_book "103" "around_world_80_days.txt" "Around the World in 80 Days"
# download_book "164" "twenty_thousand_leagues.txt" "Twenty Thousand Leagues Under the Sea"
# download_book "18857" "journey_center_earth.txt" "Journey to the Center of the Earth"
# download_book "521" "robinson_crusoe.txt" "Robinson Crusoe"

# echo ""
# echo "=== SCIENCE FICTION & FANTASY ==="
# download_book "35" "time_machine.txt" "The Time Machine"
# download_book "36" "war_of_worlds.txt" "The War of the Worlds"
# download_book "5230" "invisible_man.txt" "The Invisible Man"
# download_book "159" "island_doctor_moreau.txt" "The Island of Doctor Moreau"
# download_book "62" "princess_of_mars.txt" "A Princess of Mars"
# download_book "139" "lost_world.txt" "The Lost World"

# echo ""
# echo "=== CHILDREN'S CLASSICS ==="
# download_book "16" "peter_pan.txt" "Peter Pan"
# download_book "113" "secret_garden.txt" "The Secret Garden"
# download_book "289" "wind_in_willows.txt" "The Wind in the Willows"
# download_book "55" "wizard_of_oz.txt" "The Wonderful Wizard of Oz"
# download_book "514" "little_women.txt" "Little Women"

# echo ""
# echo "=== GOTHIC & HORROR ==="
# download_book "345" "dracula.txt" "Dracula"
# download_book "43" "jekyll_hyde.txt" "Dr Jekyll and Mr Hyde"

echo ""
echo "=== SHERLOCK_HOLMES ==="
download_book "244" "study_in_scarlet.txt" "Study In Scarlet"
download_book "2097" "sign_of_four.txt" "The Sign of Four"
download_book "834" "memoirs_sherlock.txt" "The Memoirs of Sherlock Holmes"
download_book "2852" "hound_baskervilles.txt" "Hound of the Baskervilles"
download_book "108" "return_sherlock.txt" "Return of Sherlock Holmes"
download_book "3289" "valley_of_fear.txt" "Valley of Fear"
download_book "2350" "his_last_bow.txt" "His Last Bow"

echo ""
echo "======================================================================"
echo "DOWNLOAD COMPLETE!"
echo "======================================================================"

# Count successful downloads
successful=$(ls -1 *.txt 2>/dev/null | wc -l)
echo ""
echo "Successfully downloaded: $successful books"
echo "Total size: $(du -sh . | cut -f1)"
echo ""
echo "Next steps:"
echo "1. Run: cd .."
echo "2. Run: python combine_all_books.py"
echo "3. This will merge all books into combined_stories.txt"
echo "4. Then run: python prepare.py"
echo "5. Finally: python train.py config/train_stories.py"
echo ""
echo "======================================================================"
