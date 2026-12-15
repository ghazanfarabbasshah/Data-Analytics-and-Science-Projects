import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("winequality-red.csv", sep=";")
print(df.head())
print(df.shape)
print(df.info())

# Count wines for each quality score
print(df["quality"].value_counts().sort_index())

# Show percentage of each quality score
print("\nPercentage distribution:")
print(df["quality"].value_counts(normalize=True).sort_index() * 100)

# Visualize quality distribution
sns.countplot(x="quality", data=df)
plt.title("Wine Quality Score Distribution")
plt.xlabel("Quality Score")
plt.ylabel("Number of Wines")
plt.show()

# Select chemical features only
features = df.drop("quality", axis=1)

# Plot distributions
features.hist(figsize=(15, 12), bins=20, edgecolor="black")

plt.suptitle("Distribution of Wine Chemical Features", fontsize=16)
plt.tight_layout()
plt.show()



# Calculate correlation between ALL numerical columns
correlation = df.corr()

# Print complete correlation matrix
print("\nComplete Correlation Matrix:\n")
print(correlation.to_string())


# Calculate correlation between all numeric columns
correlation = df.corr()

# Create heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Wine Quality Dataset")
plt.show()