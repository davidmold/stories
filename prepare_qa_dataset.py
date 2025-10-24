"""
Generate Q&A dataset for fine-tuning on all 8 public domain books.

Creates questions about:
- Characters and their properties
- Plot events and sequences
- Objects and locations
- Themes and relationships
"""

import os
import pickle
import numpy as np
import tiktoken

# Q&A pairs for each book
qa_pairs = {
    "Alice in Wonderland": [
        # Basic who/what questions
        ("Q: Who is Alice?", "A: Alice is a young girl who falls down a rabbit hole into Wonderland."),
        ("Q: What is the Cheshire Cat?", "A: The Cheshire Cat is a cat that can disappear and reappear, leaving only its grin."),
        ("Q: What does Alice drink to change size?", "A: Alice drinks a potion from a bottle to change her size."),
        ("Q: Who is the Mad Hatter?", "A: The Mad Hatter is a character who hosts a never-ending tea party."),
        ("Q: Who is the White Rabbit?", "A: The White Rabbit is a rabbit in a waistcoat who is always late and leads Alice to Wonderland."),
        ("Q: Who is the Queen of Hearts?", "A: The Queen of Hearts is the ruler of Wonderland who often orders executions."),
        ("Q: What is a tea party?", "A: A tea party is a gathering where people drink tea, and the Mad Hatter hosts one."),
        ("Q: Who is the Caterpillar?", "A: The Caterpillar is a creature who sits on a mushroom and smokes a hookah."),

        # Yes/no questions
        ("Q: Can animals talk in Wonderland?", "A: Yes, animals can talk in Wonderland."),
        ("Q: Does Alice grow and shrink?", "A: Yes, Alice grows and shrinks multiple times in Wonderland."),
        ("Q: Is the Queen of Hearts angry?", "A: Yes, the Queen of Hearts is often angry and shouts 'Off with their heads!'"),
        ("Q: Does the Cheshire Cat smile?", "A: Yes, the Cheshire Cat is famous for its grin."),
        ("Q: Is Wonderland a real place?", "A: No, Wonderland is a fantasy world Alice dreams about."),

        # Where/when questions
        ("Q: Where does Alice go?", "A: Alice goes down a rabbit hole to Wonderland."),
        ("Q: Where does the Mad Hatter live?", "A: The Mad Hatter is found at a tea party in Wonderland."),

        # How/why questions
        ("Q: How does Alice get to Wonderland?", "A: Alice falls down a rabbit hole while chasing the White Rabbit."),
        ("Q: Why does Alice follow the rabbit?", "A: Alice follows the White Rabbit because she is curious about where he is going."),
        ("Q: How does Alice change size?", "A: Alice changes size by drinking potions and eating cakes."),

        # Comparison and inference
        ("Q: What makes Wonderland strange?", "A: Wonderland is strange because animals talk, logic does not work, and impossible things happen."),
        ("Q: What does Alice learn in Wonderland?", "A: Alice learns to question reality and think for herself."),
    ],

    "Pride and Prejudice": [
        # Basic who/what questions
        ("Q: Who is Elizabeth Bennet?", "A: Elizabeth Bennet is the intelligent and independent second daughter of the Bennet family."),
        ("Q: Who is Mr. Darcy?", "A: Mr. Darcy is a wealthy gentleman who initially appears proud but is actually honorable."),
        ("Q: Who is Jane Bennet?", "A: Jane Bennet is Elizabeth's elder sister, known for her beauty and kindness."),
        ("Q: Who is Mr. Bingley?", "A: Mr. Bingley is a wealthy and friendly gentleman who falls in love with Jane Bennet."),
        ("Q: Who is Mr. Wickham?", "A: Mr. Wickham is a charming but deceitful officer who lies about Mr. Darcy."),
        ("Q: Who is Lydia Bennet?", "A: Lydia Bennet is the youngest Bennet sister who elopes with Mr. Wickham."),
        ("Q: What is Pemberley?", "A: Pemberley is Mr. Darcy's grand estate in Derbyshire."),
        ("Q: Who is Lady Catherine?", "A: Lady Catherine de Bourgh is Mr. Darcy's proud and interfering aunt."),
        ("Q: Who is Mr. Collins?", "A: Mr. Collins is a pompous clergyman who proposes to Elizabeth."),

        # Yes/no questions
        ("Q: Does Elizabeth marry Mr. Darcy?", "A: Yes, Elizabeth eventually marries Mr. Darcy after overcoming her prejudice."),
        ("Q: Is Mr. Darcy rich?", "A: Yes, Mr. Darcy is very wealthy and owns a large estate called Pemberley."),
        ("Q: Does Jane marry Mr. Bingley?", "A: Yes, Jane Bennet marries Mr. Bingley."),
        ("Q: Does Elizabeth like Mr. Darcy at first?", "A: No, Elizabeth initially dislikes Mr. Darcy because she thinks he is proud."),
        ("Q: Is Mr. Wickham honest?", "A: No, Mr. Wickham is dishonest and lies about his past."),
        ("Q: Does Mrs. Bennet want her daughters to marry?", "A: Yes, Mrs. Bennet is obsessed with finding husbands for her daughters."),

        # Where/when questions
        ("Q: Where does the Bennet family live?", "A: The Bennet family lives at Longbourn in Hertfordshire."),
        ("Q: Where does Elizabeth visit Mr. Darcy?", "A: Elizabeth visits Mr. Darcy's estate Pemberley."),

        # About the family
        ("Q: What is the Bennet family like?", "A: The Bennet family has five daughters and limited finances."),
        ("Q: How many sisters does Elizabeth have?", "A: Elizabeth has four sisters: Jane, Mary, Kitty, and Lydia."),

        # How/why questions
        ("Q: Why does Elizabeth refuse Mr. Darcy's first proposal?", "A: Elizabeth refuses because she believes he is proud and has wronged Mr. Wickham."),
        ("Q: How does Elizabeth's opinion of Mr. Darcy change?", "A: Elizabeth's opinion changes when she reads his letter and visits Pemberley."),
        ("Q: Why is the book called Pride and Prejudice?", "A: The title refers to Mr. Darcy's pride and Elizabeth's prejudice against him."),

        # Themes and relationships
        ("Q: What is the main theme of Pride and Prejudice?", "A: The main theme is overcoming first impressions and social prejudices to find love."),
        ("Q: What does Elizabeth value?", "A: Elizabeth values intelligence, independence, and marrying for love rather than money."),
    ],

    "Sherlock Holmes": [
        # Basic who/what questions
        ("Q: Who is Sherlock Holmes?", "A: Sherlock Holmes is a famous detective who solves mysteries using logic and observation."),
        ("Q: Who is Dr. Watson?", "A: Dr. Watson is Sherlock Holmes' friend and companion who documents his cases."),
        ("Q: Who is Mrs. Hudson?", "A: Mrs. Hudson is the landlady at 221B Baker Street where Holmes lives."),
        ("Q: Who is Inspector Lestrade?", "A: Inspector Lestrade is a Scotland Yard detective who often consults Holmes."),
        ("Q: What is deduction?", "A: Deduction is the method Holmes uses to solve cases by logical reasoning from clues."),
        ("Q: What does Holmes smoke?", "A: Holmes smokes a pipe while thinking about cases."),

        # Yes/no questions
        ("Q: Is Sherlock Holmes a detective?", "A: Yes, Sherlock Holmes is a consulting detective."),
        ("Q: Can Sherlock Holmes solve mysteries?", "A: Yes, Sherlock Holmes can solve even the most difficult mysteries."),
        ("Q: Does Watson write about Holmes?", "A: Yes, Dr. Watson writes accounts of Holmes' adventures."),
        ("Q: Is Holmes married?", "A: No, Sherlock Holmes is not married and is devoted to his work."),
        ("Q: Does Holmes use a magnifying glass?", "A: Yes, Holmes uses a magnifying glass to examine clues closely."),

        # Where/when questions
        ("Q: Where does Sherlock Holmes live?", "A: Sherlock Holmes lives at 221B Baker Street in London."),
        ("Q: Where is Baker Street?", "A: Baker Street is in London where Holmes has his residence."),
        ("Q: When does Sherlock Holmes work?", "A: Holmes works whenever there is an interesting case to solve."),

        # How/why questions
        ("Q: How does Holmes solve cases?", "A: Holmes solves cases by observing tiny details and using logical deduction."),
        ("Q: Why is Holmes famous?", "A: Holmes is famous for his brilliant mind and ability to solve impossible cases."),
        ("Q: How does Holmes know so much?", "A: Holmes knows much through careful study, observation, and a vast knowledge of crime."),

        # Skills and methods
        ("Q: What are Holmes' special skills?", "A: Holmes has skills in observation, deduction, chemistry, and disguise."),
        ("Q: What makes Holmes a great detective?", "A: Holmes is great because he notices details others miss and thinks logically."),
        ("Q: What is Holmes' relationship with Watson?", "A: Holmes and Watson are close friends and partners in solving crimes."),

        # Comparisons
        ("Q: Is Holmes smarter than the police?", "A: Yes, Holmes often solves cases that baffle Scotland Yard detectives."),
        ("Q: What does Holmes think of ordinary people?", "A: Holmes thinks most people fail to observe and reason properly."),
    ],

    "Dorian Gray": [
        # Basic who/what questions
        ("Q: Who is Dorian Gray?", "A: Dorian Gray is a young man whose portrait ages while he remains young."),
        ("Q: Who is Basil Hallward?", "A: Basil Hallward is the artist who paints Dorian Gray's portrait."),
        ("Q: Who is Lord Henry?", "A: Lord Henry is a cynical aristocrat who influences Dorian with his hedonistic philosophy."),
        ("Q: What is the portrait?", "A: The portrait is a painting of Dorian that ages and shows his sins."),
        ("Q: What is special about Dorian's portrait?", "A: Dorian's portrait ages and shows his sins while he stays young and beautiful."),

        # Yes/no questions
        ("Q: Does Dorian stay young?", "A: Yes, Dorian stays young while his portrait ages."),
        ("Q: Is the portrait magical?", "A: Yes, the portrait has a supernatural quality that reflects Dorian's soul."),
        ("Q: Does Dorian live a moral life?", "A: No, Dorian lives a life of pleasure and sin."),
        ("Q: Does the portrait change?", "A: Yes, the portrait changes to reflect Dorian's corruption."),
        ("Q: Is Dorian beautiful?", "A: Yes, Dorian is extraordinarily beautiful and stays that way."),

        # How/why questions
        ("Q: How does Dorian stay young?", "A: Dorian stays young through a supernatural curse tied to his portrait."),
        ("Q: Why does the portrait age?", "A: The portrait ages because it bears the burden of Dorian's sins and aging."),
        ("Q: What influences Dorian?", "A: Lord Henry's philosophy of hedonism and pleasure influences Dorian."),
        ("Q: Why does Dorian make a wish?", "A: Dorian wishes to stay young forever while viewing his beautiful portrait."),

        # Themes and morality
        ("Q: What is the theme of Dorian Gray?", "A: The theme is the corruption of beauty and the consequences of vanity."),
        ("Q: What does the portrait represent?", "A: The portrait represents Dorian's soul and the truth of his moral decay."),
        ("Q: What happens to people around Dorian?", "A: People around Dorian often suffer or die because of his influence."),
        ("Q: What does Dorian fear?", "A: Dorian fears that others will discover his hideous portrait."),

        # Plot and consequences
        ("Q: Where does Dorian hide the portrait?", "A: Dorian hides the portrait in a locked room in his house."),
        ("Q: What does Dorian value most?", "A: Dorian values youth, beauty, and pleasure above all else."),
    ],

    "Moby Dick": [
        # Basic who/what questions
        ("Q: Who is Captain Ahab?", "A: Captain Ahab is the obsessed captain who hunts the white whale Moby Dick."),
        ("Q: What is Moby Dick?", "A: Moby Dick is a giant white whale that Captain Ahab pursues."),
        ("Q: Who is Ishmael?", "A: Ishmael is the narrator who joins the crew of the Pequod."),
        ("Q: What is the Pequod?", "A: The Pequod is the whaling ship captained by Ahab."),
        ("Q: Who is Queequeg?", "A: Queequeg is a skilled harpooner and Ishmael's friend."),
        ("Q: Who is Starbuck?", "A: Starbuck is the first mate of the Pequod who questions Ahab's obsession."),
        ("Q: What is a whaling ship?", "A: A whaling ship is a vessel used to hunt whales for their oil."),

        # Yes/no questions
        ("Q: Is Moby Dick a whale?", "A: Yes, Moby Dick is a great white sperm whale."),
        ("Q: Is Ahab obsessed?", "A: Yes, Ahab is obsessed with killing Moby Dick."),
        ("Q: Does Ahab have a wooden leg?", "A: Yes, Ahab lost his leg to Moby Dick and has a wooden prosthetic."),
        ("Q: Is Moby Dick white?", "A: Yes, Moby Dick is a rare white whale."),
        ("Q: Does Ishmael survive?", "A: Yes, Ishmael is the sole survivor of the Pequod."),

        # How/why questions
        ("Q: Why does Ahab hunt Moby Dick?", "A: Ahab hunts Moby Dick for revenge because the whale took his leg."),
        ("Q: How did Ahab lose his leg?", "A: Ahab lost his leg in a previous encounter with Moby Dick."),
        ("Q: Why is the whale called Moby Dick?", "A: Moby Dick is the whale's name, known among whalers as a legendary creature."),
        ("Q: What drives Ahab?", "A: Ahab is driven by revenge and obsession with the white whale."),

        # Themes and symbolism
        ("Q: What does Moby Dick symbolize?", "A: Moby Dick symbolizes nature's power and the unknowable forces of the universe."),
        ("Q: What is Ahab's fatal flaw?", "A: Ahab's fatal flaw is his obsessive desire for revenge."),
        ("Q: What happens to the Pequod?", "A: The Pequod is destroyed by Moby Dick at the end."),

        # Setting and context
        ("Q: Where does the story take place?", "A: The story takes place on the ocean during a whaling voyage."),
        ("Q: What is the crew looking for?", "A: The crew is hunting whales, but Ahab seeks only Moby Dick."),
        ("Q: What is whaling?", "A: Whaling is the hunting of whales for their oil and other products."),
    ],

    "Frankenstein": [
        # Basic who/what questions
        ("Q: Who is Victor Frankenstein?", "A: Victor Frankenstein is a scientist who creates a living creature from dead body parts."),
        ("Q: What does Frankenstein create?", "A: Frankenstein creates a living creature, often called the monster."),
        ("Q: Who is the creature?", "A: The creature is a being made by Frankenstein from dead body parts."),
        ("Q: Who is Elizabeth?", "A: Elizabeth is Victor's adopted sister and fiancée."),
        ("Q: Who is Robert Walton?", "A: Robert Walton is an explorer who meets Victor and hears his story."),
        ("Q: What is natural philosophy?", "A: Natural philosophy is the old term for science, which Victor studies."),

        # Yes/no questions
        ("Q: Is the creature alive?", "A: Yes, the creature is brought to life by Frankenstein."),
        ("Q: Does the creature speak?", "A: Yes, the creature learns to speak and is intelligent."),
        ("Q: Is Frankenstein a scientist?", "A: Yes, Victor Frankenstein is a scientist who studies natural philosophy."),
        ("Q: Does Victor regret his creation?", "A: Yes, Victor immediately regrets creating the creature."),
        ("Q: Is the creature evil?", "A: No, the creature becomes violent only after being rejected and mistreated."),
        ("Q: Does the creature have a name?", "A: No, the creature is never given a proper name in the book."),

        # How/why questions
        ("Q: How does Victor create life?", "A: Victor creates life using electricity and dead body parts."),
        ("Q: Why does Victor create the creature?", "A: Victor creates the creature to discover the secret of life and achieve scientific glory."),
        ("Q: Why does the creature become violent?", "A: The creature becomes violent because everyone rejects him and he is lonely."),
        ("Q: How does the creature learn to speak?", "A: The creature learns to speak by secretly observing a family."),

        # Themes and morality
        ("Q: What is the theme of Frankenstein?", "A: The theme is the danger of playing God and the responsibility of creators."),
        ("Q: What does the creature want?", "A: The creature wants companionship and acceptance from humans."),
        ("Q: What happens to Victor's family?", "A: The creature kills several members of Victor's family in revenge."),
        ("Q: Who is the real monster?", "A: Both Victor and the creature can be seen as monsters in different ways."),

        # Plot and setting
        ("Q: Where does Victor study?", "A: Victor studies at the University of Ingolstadt."),
        ("Q: Where does the story take place?", "A: The story takes place in Geneva, Germany, and the Arctic."),
        ("Q: What happens to Victor in the end?", "A: Victor dies while pursuing the creature in the Arctic."),
    ],

    "A Tale of Two Cities": [
        # Basic who/what questions
        ("Q: What are the two cities?", "A: The two cities are London and Paris during the French Revolution."),
        ("Q: Who is Sydney Carton?", "A: Sydney Carton is a lawyer who sacrifices himself for love."),
        ("Q: Who is Charles Darnay?", "A: Charles Darnay is a French aristocrat who renounces his title and moves to England."),
        ("Q: Who is Lucie Manette?", "A: Lucie Manette is the daughter of Dr. Manette and the woman both Carton and Darnay love."),
        ("Q: Who is Dr. Manette?", "A: Dr. Manette is a doctor who was imprisoned in the Bastille for many years."),
        ("Q: Who is Madame Defarge?", "A: Madame Defarge is a vengeful revolutionary who knits a register of those to be killed."),
        ("Q: What is the Bastille?", "A: The Bastille is a French prison where Dr. Manette was held."),

        # Yes/no questions
        ("Q: Does Sydney Carton sacrifice himself?", "A: Yes, Sydney Carton sacrifices his life for Charles Darnay."),
        ("Q: Does Lucie marry Darnay?", "A: Yes, Lucie Manette marries Charles Darnay."),
        ("Q: Is Sydney Carton a hero?", "A: Yes, Sydney Carton becomes a hero through his ultimate sacrifice."),
        ("Q: Does the story involve revolution?", "A: Yes, the French Revolution is central to the story."),

        # When/where questions
        ("Q: When does this story take place?", "A: The story takes place during the French Revolution."),
        ("Q: Where is Dr. Manette imprisoned?", "A: Dr. Manette is imprisoned in the Bastille in Paris."),

        # How/why questions
        ("Q: Why does Sydney Carton die?", "A: Sydney Carton dies to save Charles Darnay because he loves Lucie."),
        ("Q: How does Carton save Darnay?", "A: Carton saves Darnay by switching places with him at the guillotine."),
        ("Q: Why was Dr. Manette imprisoned?", "A: Dr. Manette was imprisoned because he knew secrets about aristocratic crimes."),

        # Themes
        ("Q: What is the theme of A Tale of Two Cities?", "A: The theme is resurrection, sacrifice, and the violence of revolution."),
        ("Q: What is the famous opening line?", "A: The famous opening is 'It was the best of times, it was the worst of times.'"),
        ("Q: What does Carton's sacrifice represent?", "A: Carton's sacrifice represents redemption and love."),

        # Revolutionary context
        ("Q: What is the guillotine?", "A: The guillotine is an execution device used during the French Revolution."),
        ("Q: Why are aristocrats targeted?", "A: Aristocrats are targeted because the poor blame them for oppression."),
    ],

    "Aesop's Fables": [
        # Basic who/what questions
        ("Q: What are Aesop's Fables?", "A: Aesop's Fables are short stories with moral lessons, often featuring animals."),
        ("Q: Who was Aesop?", "A: Aesop was an ancient Greek storyteller who created many famous fables."),
        ("Q: What is a fable?", "A: A fable is a short story that teaches a moral lesson."),
        ("Q: What is a moral?", "A: A moral is a lesson about right and wrong taught by a story."),

        # Yes/no questions
        ("Q: Do animals talk in the fables?", "A: Yes, animals talk and act like humans in Aesop's Fables."),
        ("Q: Are there lessons in fables?", "A: Yes, each fable teaches a moral lesson."),
        ("Q: Are fables short?", "A: Yes, fables are short stories that can be told quickly."),

        # Specific fables
        ("Q: What is the moral of the Tortoise and Hare?", "A: The moral is that slow and steady wins the race."),
        ("Q: What happens in the Tortoise and Hare?", "A: The slow tortoise beats the fast hare who stops to rest during a race."),
        ("Q: What is the Boy Who Cried Wolf about?", "A: It is about a boy who lies about a wolf until no one believes him."),
        ("Q: What is the moral of the Boy Who Cried Wolf?", "A: The moral is that liars are not believed even when they tell the truth."),
        ("Q: What is the Fox and the Grapes about?", "A: A fox cannot reach grapes and calls them sour."),
        ("Q: What does sour grapes mean?", "A: Sour grapes means pretending you do not want something you cannot have."),
        ("Q: What is the Ant and the Grasshopper about?", "A: The ant works hard while the grasshopper plays, then the ant is prepared for winter."),
        ("Q: What is the moral of the Ant and the Grasshopper?", "A: The moral is to work hard and prepare for the future."),

        # Why/how questions
        ("Q: Why do fables use animals?", "A: Fables use animals to make lessons memorable and universal."),
        ("Q: How do fables teach?", "A: Fables teach by showing consequences of behavior in simple stories."),

        # General themes
        ("Q: What do fables teach?", "A: Fables teach about virtues like honesty, hard work, and wisdom."),
        ("Q: Are fables for children?", "A: Fables are for everyone, but they are simple enough for children to understand."),
        ("Q: What makes a good fable?", "A: A good fable has a clear moral and memorable characters."),
    ],
}

def prepare_qa_dataset():
    """Prepare Q&A dataset using tiktoken (same as training data)"""

    # Use tiktoken GPT-2 encoding
    print("Using tiktoken GPT-2 encoding (BPE tokenizer)...")
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab

    print(f"Vocabulary size: {vocab_size}")

    # Flatten all Q&A pairs
    all_qa = []
    for book, pairs in qa_pairs.items():
        all_qa.extend(pairs)

    print(f"Total Q&A pairs: {len(all_qa)}")

    # Tokenize and encode all Q&A pairs
    encoded_qa = []

    for question, answer in all_qa:
        # Combine Q&A with newline separator
        text = f"{question} {answer}\n"

        # Encode using tiktoken
        tokens = enc.encode(text)
        encoded_qa.extend(tokens)

    print(f"Total tokens: {len(encoded_qa)}")

    # Split 90/10 train/val
    n = len(encoded_qa)
    train_ids = encoded_qa[:int(n*0.9)]
    val_ids = encoded_qa[int(n*0.9):]

    print(f"Train tokens: {len(train_ids)}")
    print(f"Val tokens: {len(val_ids)}")

    # Save as binary files
    os.makedirs('data/qa_finetune', exist_ok=True)

    train_ids = np.array(train_ids, dtype=np.uint16)
    val_ids = np.array(val_ids, dtype=np.uint16)

    train_ids.tofile('data/qa_finetune/train.bin')
    val_ids.tofile('data/qa_finetune/val.bin')

    # Save meta.pkl with tiktoken info
    meta = {
        'vocab_size': vocab_size,
        'tokenizer': 'tiktoken',
        'encoding': 'gpt2',
        'source': 'qa_finetune',
    }
    with open('data/qa_finetune/meta.pkl', 'wb') as f:
        pickle.dump(meta, f)

    print("\nDataset prepared successfully!")
    print("Location: data/qa_finetune/")
    print(f"  train.bin: {len(train_ids)} tokens")
    print(f"  val.bin: {len(val_ids)} tokens")
    print(f"  meta.pkl: tiktoken gpt2 encoding ({vocab_size} vocab)")

if __name__ == '__main__':
    prepare_qa_dataset()
