# Import required libraries
import pandas as pd
import re
from spellchecker import SpellChecker

# Load the text file
with open("Book1.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Display basic information
print("Total characters:", len(text))
print("\nFirst 500 characters:\n")
print(text[:500])

# Convert text to lowercase
text = text.lower()

# Remove Project Gutenberg introduction and license
start_marker = "*** start of the project gutenberg ebook"
end_marker = "*** end of the project gutenberg ebook"

if start_marker in text and end_marker in text:
    text = text.split(start_marker, 1)[1]
    text = text.split(end_marker, 1)[0]

# Remove punctuation and numbers
text = re.sub(r"[^a-z\s]", " ", text)

# Tokenization: split text into individual words
words = text.split()

# Display results
print("\nTotal words:", len(words))
print("\nFirst 30 words:")
print(words[:30])

print("\nUnique words:", len(set(words)))


# -----------------Explore Word Frequency-----------------
from collections import Counter
import matplotlib.pyplot as plt

# Count word frequencies
word_counts = Counter(words)

# Get the 20 most frequent words
top_20 = word_counts.most_common(20)

print("\nTop 20 Most Frequent Words:")
for word, count in top_20:
    print(word, ":", count)

# Prepare data for visualization
top_words = [item[0] for item in top_20]
top_counts = [item[1] for item in top_20]

# Create bar chart
plt.figure(figsize=(12, 6))
plt.bar(top_words, top_counts)
plt.title("Top 20 Most Frequent Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --------------------------Biagram Model--------------------------
from collections import defaultdict

# Create a bigram model
bigram_model = defaultdict(Counter)

# Build word pairs
for i in range(len(words) - 1):
    current_word = words[i]
    next_word = words[i + 1]

    bigram_model[current_word][next_word] += 1

# Function to predict next word
def autocomplete(prefix, top_n=3):
    prefix = prefix.lower()

    if prefix in bigram_model:
        predictions = bigram_model[prefix].most_common(top_n)

        return predictions
    else:
        return "No predictions found."


# Test autocomplete
test_words = ["alice", "the", "rabbit", "said", "queen"]

for word in test_words:
    print(f"\nInput: {word}")
    print("Predictions:", autocomplete(word))


# -----------------------Test autocomplete with 10 input prefixes------------------
test_words = [
    "alice",
    "the",
    "rabbit",
    "said",
    "queen",
    "king",
    "she",
    "was",
    "little",
    "mock"
]

print("\nAUTOCOMPLETE PREDICTIONS")
print("-" * 40)

for word in test_words:
    print(f"\nInput: {word}")

    predictions = autocomplete(word, top_n=3)

    if predictions:
        for predicted_word, frequency in predictions:
            print(f"{predicted_word} : {frequency}")
    else:
        print("No predictions found.")


# -----------------Build Trigram Model-------------------------
# Create a trigram model
trigram_model = defaultdict(Counter)

# Build three-word sequences
for i in range(len(words) - 2):
    first_word = words[i]
    second_word = words[i + 1]
    next_word = words[i + 2]

    prefix = (first_word, second_word)

    trigram_model[prefix][next_word] += 1


# Trigram autocomplete function
def trigram_autocomplete(word1, word2, top_n=3):

    prefix = (word1.lower(), word2.lower())

    if prefix in trigram_model:
        return trigram_model[prefix].most_common(top_n)

    else:
        return []


# Test trigram model
test_prefixes = [
    ("alice", "was"),
    ("in", "the"),
    ("white", "rabbit"),
    ("said", "the"),
    ("mock", "turtle")
]

print("\nTRIGRAM AUTOCOMPLETE PREDICTIONS")
print("-" * 45)

for word1, word2 in test_prefixes:
    print(f"\nInput: {word1} {word2}")

    predictions = trigram_autocomplete(word1, word2)

    for word, frequency in predictions:
        print(f"{word} : {frequency}")

    if not predictions:
        print("No predictions found.")


# -----------------COmparision Bigram and Trigram-------------------
# Compare Bigram and Trigram models

comparison_inputs = [
    ("alice", "was"),
    ("in", "the"),
    ("white", "rabbit"),
    ("said", "the"),
    ("mock", "turtle")
]

print("\nBIGRAM VS TRIGRAM COMPARISON")
print("=" * 55)

for word1, word2 in comparison_inputs:

    print(f"\nInput: {word1} {word2}")

    # Bigram uses only the last word
    bigram_predictions = autocomplete(word2, top_n=3)

    # Trigram uses both words
    trigram_predictions = trigram_autocomplete(word1, word2, top_n=3)

    print("Bigram predictions:")
    print(bigram_predictions)

    print("Trigram predictions:")
    print(trigram_predictions)

    # ----------------------------Initial Spell Correction-------------------------
    # Initialize spell checker
spell = SpellChecker()

# Test misspelled words
misspelled_words = [
    "alce",
    "rabit",
    "wondrland",
    "queeen",
    "turtel",
    "beginnig",
    "sistter",
    "curiossity",
    "advenure",
    "hapy"
]

print("\nAUTOCORRECT RESULTS")
print("-" * 40)

for word in misspelled_words:
    correction = spell.correction(word)
    print(f"{word} -> {correction}")


# ----------------Test dataset: misspelled words and their correct forms----------------

test_data = {
    "alce": "alice",
    "rabit": "rabbit",
    "wondrland": "wonderland",
    "queeen": "queen",
    "turtel": "turtle",
    "beginnig": "beginning",
    "sistter": "sister",
    "curiossity": "curiosity",
    "advenure": "adventure",
    "hapy": "happy",
    "frend": "friend",
    "thik": "think",
    "runnig": "running",
    "becaus": "because",
    "somthing": "something",
    "importent": "important",
    "beautifull": "beautiful",
    "childern": "children",
    "watter": "water",
    "conversasion": "conversation"
}

print("\nAUTOCORRECT RESULTS")
print("-" * 45)

correct_predictions = 0

for wrong_word, actual_word in test_data.items():

    predicted_word = spell.correction(wrong_word)

    if predicted_word == actual_word:
        correct_predictions += 1

    print(
        f"{wrong_word} -> {predicted_word} "
        f"(Expected: {actual_word})"
    )

accuracy = (correct_predictions / len(test_data)) * 100

print("\nCorrect predictions:", correct_predictions)
print("Total test words:", len(test_data))
print(f"Correction Accuracy: {accuracy:.2f}%")


# ---------------------Custom Levenshtein Distance Autocorrect---------------------

def levenshtein_distance(word1, word2):
    rows = len(word1) + 1
    cols = len(word2) + 1

    matrix = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        matrix[i][0] = i

    for j in range(cols):
        matrix[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            cost = 0 if word1[i-1] == word2[j-1] else 1

            matrix[i][j] = min(
                matrix[i-1][j] + 1,
                matrix[i][j-1] + 1,
                matrix[i-1][j-1] + cost
            )

    return matrix[-1][-1]


def custom_autocorrect(word):
    distances = {
        candidate: levenshtein_distance(word, candidate)
        for candidate in word_counts
    }

    min_distance = min(distances.values())

    candidates = [
        candidate for candidate, distance in distances.items()
        if distance == min_distance
    ]

    return max(candidates, key=lambda x: word_counts[x])


print("\nCUSTOM AUTOCORRECT RESULTS")
print("-" * 45)

for wrong_word, actual_word in test_data.items():
    predicted_word = custom_autocorrect(wrong_word)
    print(f"{wrong_word} -> {predicted_word} (Expected: {actual_word})")

# -------------------------Custom Auto Correct Accuracy--------------------
custom_correct = 0

for wrong_word, actual_word in test_data.items():
    predicted_word = custom_autocorrect(wrong_word)

    if predicted_word == actual_word:
        custom_correct += 1

custom_accuracy = (custom_correct / len(test_data)) * 100

print("\nCUSTOM AUTOCORRECT EVALUATION")
print("-" * 45)
print("Correct predictions:", custom_correct)
print("Total test words:", len(test_data))
print(f"Correction Accuracy: {custom_accuracy:.2f}%")

#------------------ Precission and Recall for Both Models-------------------
from sklearn.metrics import precision_score, recall_score

actual = []
pyspell_predictions = []
custom_predictions = []

for wrong_word, actual_word in test_data.items():

    actual.append(actual_word)

    pyspell_predictions.append(spell.correction(wrong_word))

    custom_predictions.append(custom_autocorrect(wrong_word))


# Calculate metrics

for name, predictions in [
    ("PySpellChecker", pyspell_predictions),
    ("Custom Levenshtein", custom_predictions)
]:

    precision = precision_score(
        actual, predictions, average="micro", zero_division=0
    )

    recall = recall_score(
        actual, predictions, average="micro", zero_division=0
    )

    print(f"\n{name}")
    print("-" * 35)
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")


# ----------------------------Autocomplete Evaluation----------------------

autocomplete_test = [
    ("alice", "and"),
    ("the", "queen"),
    ("rabbit", "hole"),
    ("said", "the"),
    ("queen", "said"),
    ("king", "and"),
    ("she", "had"),
    ("was", "a"),
    ("little", "thing"),
    ("mock", "turtle")
]

hits = 0
total_predictions = 0

print("\nAUTOCOMPLETE EVALUATION")
print("-" * 45)

for prefix, actual_next_word in autocomplete_test:

    predictions = autocomplete(prefix, top_n=3)

    predicted_words = [word for word, count in predictions]

    is_correct = actual_next_word in predicted_words

    if is_correct:
        hits += 1

    total_predictions += 1

    print(
        f"{prefix} -> {predicted_words} | "
        f"Expected: {actual_next_word} | "
        f"Correct: {is_correct}"
    )

precision_at_3 = hits / (total_predictions * 3)
recall_at_3 = hits / total_predictions

print("\nPrecision@3:", round(precision_at_3 * 100, 2), "%")
print("Recall@3:", round(recall_at_3 * 100, 2), "%")
print("Hit Rate@3:", round(recall_at_3 * 100, 2), "%")


# -----------------------Confsuion Matrix For AutoCorrect------------------
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Actual labels: all test words require correction
actual_labels = [1] * len(test_data)

# 1 = Correct correction, 0 = Incorrect correction

pyspell_labels = [
    1 if spell.correction(wrong) == expected else 0
    for wrong, expected in test_data.items()
]

custom_labels = [
    1 if custom_autocorrect(wrong) == expected else 0
    for wrong, expected in test_data.items()
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, labels, title in [
    (axes[0], pyspell_labels, "PySpellChecker"),
    (axes[1], custom_labels, "Custom Levenshtein")
]:

    cm = confusion_matrix(
        actual_labels, labels, labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Incorrect", "Correct"]
    )

    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)

plt.tight_layout()
plt.show()