
# ==========================================
# TASK 3: SENTIMENT ANALYSIS
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("Tweets.csv")

# Display first five records
print("First Five Records:")
print(df.head())

# Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Check dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check number of tweets in each sentiment category
print("\nSentiment Distribution:")
print(df["airline_sentiment"].value_counts())

# Calculate sentiment percentages
print("\nSentiment Percentages:")
print(
    df["airline_sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ----------------------------Check duplicate records--------------------------
print("Total Duplicate Rows:", df.duplicated().sum())

# Check duplicate tweet texts
print("\nDuplicate Tweet Texts:", df["text"].duplicated().sum())

# Display a few sample tweets
print("\nSample Tweet Texts:")
for tweet in df["text"].head(10):
    print("-", tweet)



# Find tweet texts that have multiple sentiment labels
sentiment_per_text = df.groupby("text")["airline_sentiment"].nunique()

# Count texts having conflicting sentiment labels
conflicting_texts = sentiment_per_text[sentiment_per_text > 1]

print("Tweet Texts With Conflicting Sentiments:", len(conflicting_texts))

# Display some examples
print("\nExamples of Conflicting Tweets:")

for tweet in conflicting_texts.index[:5]:
    print("\nTweet:", tweet)
    print(
        df.loc[df["text"] == tweet, "airline_sentiment"].value_counts()
    )


# Remove exact duplicate rows
df = df.drop_duplicates()

print("Dataset Shape After Removing Exact Duplicates:")
print(df.shape)

# Identify tweets with conflicting sentiment labels
sentiment_per_text = df.groupby("text")["airline_sentiment"].nunique()

conflicting_texts = sentiment_per_text[sentiment_per_text > 1].index

# Remove tweets with conflicting sentiment labels
df = df[~df["text"].isin(conflicting_texts)]

print("\nDataset Shape After Removing Conflicting Tweets:")
print(df.shape)

# Verify duplicate tweets
print("\nRemaining Duplicate Tweet Texts:", df["text"].duplicated().sum())


