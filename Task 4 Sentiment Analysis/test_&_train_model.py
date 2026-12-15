# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk


from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression



# Download required NLTK resources (only downloads if needed)
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# Load the dataset
df = pd.read_csv("Tweets.csv")

# Remove exact duplicate rows
df = df.drop_duplicates()

print("Dataset Shape After Removing Exact Duplicates:")
print(df.shape)

# Identify tweets with conflicting sentiment labels
sentiment_per_text = df.groupby("text")["airline_sentiment"].nunique()

conflicting_texts = sentiment_per_text[sentiment_per_text > 1].index

# Remove tweets with conflicting sentiment labels
df = df[~df["text"].isin(conflicting_texts)]

print(df.shape)


# --------------------------Select input features and target variable------------------

X = df["text"]
y = df["airline_sentiment"]

# Display their shapes
print("Input Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# Display sample input data
print("\nSample Tweets:")
print(X.head())

# Display target labels
print("\nSample Sentiment Labels:")
print(y.head())


# ------------------------------NLP--------------------------------

# Create a set of English stopwords
stop_words = set(stopwords.words("english"))

# Keep important negative words because they affect sentiment
stop_words = stop_words - {"not", "no", "nor", "never"}




# Improved text cleaning function
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Decode HTML entities
    import html
    text = html.unescape(text)

    # Expand common contractions before removing punctuation
    text = re.sub(r"\bdidn't\b", "did not", text)
    text = re.sub(r"\bdoesn't\b", "does not", text)
    text = re.sub(r"\bdon't\b", "do not", text)
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bisn't\b", "is not", text)
    text = re.sub(r"\baren't\b", "are not", text)
    text = re.sub(r"\bwasn't\b", "was not", text)
    text = re.sub(r"\bweren't\b", "were not", text)
    text = re.sub(r"\bwouldn't\b", "would not", text)
    text = re.sub(r"\bcouldn't\b", "could not", text)
    text = re.sub(r"\bshouldn't\b", "should not", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove Twitter mentions
    text = re.sub(r"@\w+", "", text)

    # Remove punctuation, numbers and special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenize text
    words = word_tokenize(text)

    # Remove stopwords while preserving negative words
    cleaned_words = [
        word for word in words if word not in stop_words
    ]

    # Join words
    return " ".join(cleaned_words)





# Apply cleaning function to all tweets
X_clean = X.apply(clean_text)


# Compare original and cleaned tweets
print("\nOriginal Tweets:")
print(X.head(10).to_string(index=False))

print("\nCleaned Tweets:")
print(X_clean.head(10).to_string(index=False))

# --------------------------Test and Train the data-----------------------------
# Split cleaned text and sentiment labels
X_train, X_test, y_train, y_test = train_test_split(
    X_clean,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display training and testing sizes
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Labels:")
print(y_train.value_counts())

print("\nTesting Labels:")
print(y_test.value_counts())


# --------------------------------Initialize TF-IDF Vectorizer--------------------------
# Initialize TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=5000)

# Learn vocabulary and calculate scores using training data
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = tfidf.transform(X_test)

# Display matrix shapes
print("\nTraining TF-IDF Shape:", X_train_tfidf.shape)
print("Testing TF-IDF Shape:", X_test_tfidf.shape)


# ----------------------------AI and ML (Naive Bayes)--------------------------------
# Initialize Multinomial Naive Bayes model
nb_model = MultinomialNB()

# Train the model using training data
nb_model.fit(X_train_tfidf, y_train)

# Predict sentiments for testing data
y_pred_nb = nb_model.predict(X_test_tfidf)

print("Naive Bayes Model Training Completed!")


# Analyze Model Accuracy and confusion matrix

# Calculate model accuracy
accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("Naive Bayes Model Evaluation")
print("--------------------------------")
print("Accuracy:", round(accuracy_nb * 100, 2), "%")

# Display precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred_nb))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_nb))


# ------------------------Logistic Regression Model----------------------
# Initialize Logistic Regression model
lr_model = LogisticRegression(max_iter=1000)

# Train the model
lr_model.fit(X_train_tfidf, y_train)

# Predict sentiments on testing data
y_pred_lr = lr_model.predict(X_test_tfidf)

print("Logistic Regression Model Training Completed!")


# Calcualte Accuracy and Confusion Matrix for Logistic regression

# Calculate Logistic Regression accuracy
accuracy_lr = accuracy_score(y_test, y_pred_lr)

print("\nLogistic Regression Model Evaluation")
print("--------------------------------------")
print("Accuracy:", round(accuracy_lr * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))



# Visualize sentiment distribution in Graph

sentiment_counts = df["airline_sentiment"].value_counts()

plt.figure(figsize=(8, 5))

sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values
)

plt.title("Distribution of Airline Tweet Sentiments")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")

plt.tight_layout()
plt.show()


