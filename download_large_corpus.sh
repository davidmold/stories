#!/bin/bash
# Download diverse text corpus for 40M model training
# Target: ~200MB of quality English text

set -e

echo "======================================================================"
echo "DOWNLOADING DIVERSE TEXT CORPUS"
echo "======================================================================"
echo "Target: ~200MB for optimal 40M parameter training"
echo ""

mkdir -p large_corpus
cd large_corpus

# 1. Project Gutenberg - Top 100 books (~50MB)
echo "=== Downloading Top 100 Project Gutenberg Books ==="
echo "This will take a few minutes..."

# Classic literature (varied genres)
books=(
    # Novels
    "1342:pride_prejudice.txt"
    "11:alice_wonderland.txt"
    "84:frankenstein.txt"
    "98:tale_two_cities.txt"
    "1400:great_expectations.txt"
    "158:emma.txt"
    "161:sense_sensibility.txt"
    "768:wuthering_heights.txt"
    "1260:jane_eyre.txt"
    "345:dracula.txt"
    "2701:moby_dick.txt"
    
    # Sherlock Holmes (all)
    "1661:sherlock_adventures.txt"
    "244:study_scarlet.txt"
    "2097:sign_four.txt"
    "834:memoirs_sherlock.txt"
    "2852:hound_baskervilles.txt"
    "108:return_sherlock.txt"
    "3289:valley_fear.txt"
    "2350:his_last_bow.txt"
    
    # Adventure
    "120:treasure_island.txt"
    "164:twenty_thousand_leagues.txt"
    "36:war_worlds.txt"
    "35:time_machine.txt"
    "76:huckleberry_finn.txt"
    
    # Philosophy & Essays
    "1232:prince_machiavelli.txt"
    "2680:meditations_marcus_aurelius.txt"
    
    # Science Fiction
    "62:princess_mars.txt"
    "159:island_doctor_moreau.txt"
    
    # More classics
    "16:peter_pan.txt"
    "55:wizard_oz.txt"
    "113:secret_garden.txt"
    "514:little_women.txt"
    "215:call_wild.txt"
    "1184:count_monte_cristo.txt"
    "1952:yellow_wallpaper.txt"
    "174:dorian_gray.txt"
)

count=0
for book in "${books[@]}"; do
    IFS=':' read -r id filename <<< "$book"
    count=$((count + 1))
    echo "[$count/${#books[@]}] Downloading $filename..."
    
    if wget -q -O "$filename" "https://www.gutenberg.org/files/$id/$id-0.txt" 2>/dev/null; then
        echo "  ✓ Success"
    elif wget -q -O "$filename" "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" 2>/dev/null; then
        echo "  ✓ Success (mirror)"
    else
        echo "  ✗ Failed"
        rm -f "$filename"
    fi
done

echo ""
echo "=== Downloading Fables & Short Stories (~10MB) ==="

# Fables and short stories
wget -q -O aesops_fables.txt "https://www.gutenberg.org/files/11339/11339-0.txt" && echo "✓ Aesop's Fables"
wget -q -O grimm_fairy_tales.txt "https://www.gutenberg.org/files/2591/2591-0.txt" && echo "✓ Grimm's Fairy Tales"
wget -q -O arabian_nights.txt "https://www.gutenberg.org/files/128/128-0.txt" && echo "✓ Arabian Nights"
wget -q -O dubliners.txt "https://www.gutenberg.org/files/2814/2814-0.txt" && echo "✓ Dubliners (Joyce)"

echo ""
echo "=== Downloading More Diverse Content (~50MB) ==="

# More variety
wget -q -O origin_species.txt "https://www.gutenberg.org/files/1228/1228-0.txt" && echo "✓ Origin of Species (Darwin)"
wget -q -O wealth_nations.txt "https://www.gutenberg.org/cache/epub/3300/pg3300.txt" && echo "✓ Wealth of Nations (Smith)"
wget -q -O odyssey.txt "https://www.gutenberg.org/files/1727/1727-0.txt" && echo "✓ The Odyssey"
wget -q -O iliad.txt "https://www.gutenberg.org/files/6130/6130-0.txt" && echo "✓ The Iliad"
wget -q -O divine_comedy.txt "https://www.gutenberg.org/files/8800/8800-0.txt" && echo "✓ Divine Comedy"
wget -q -O republic_plato.txt "https://www.gutenberg.org/files/1497/1497-0.txt" && echo "✓ The Republic (Plato)"
wget -q -O pride_and_prejudice.txt "https://www.gutenberg.org/files/1342/1342-0.txt" && echo "✓ Pride & Prejudice"

echo ""
echo "======================================================================"
echo "DOWNLOAD COMPLETE!"
echo "======================================================================"

successful=$(ls -1 *.txt 2>/dev/null | wc -l)
total_size=$(du -sh . | cut -f1)

echo ""
echo "Books downloaded: $successful"
echo "Total size: $total_size"
echo ""
echo "Next steps:"
echo "1. cd .."
echo "2. python combine_large_corpus.py"
echo "3. python train.py config/train_large_corpus.py"
echo ""
echo "======================================================================"
