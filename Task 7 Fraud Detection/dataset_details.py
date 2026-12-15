
# Task 3: Credit Card Fraud Detection

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("creditcard.csv")

# Display first five records
print("First Five Records:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nDataset Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


# ------------------------------------Removing Duplicates--------------------------------
# Remove duplicate records
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:")
print(df.shape)

# Analyze transaction classes
class_counts = df["Class"].value_counts()

print("\nTransaction Class Distribution:")
print(class_counts)

# Calculate percentages
class_percentages = df["Class"].value_counts(normalize=True) * 100

print("\nClass Distribution Percentage:")
print(class_percentages.round(3))

# Display fraud percentage separately
fraud_percentage = class_percentages[1]

print("\nFraudulent Transactions Percentage:")
print(round(fraud_percentage, 3), "%")


# ----------------------------------Graph---------------------------
# Compare transaction amounts for fraud and legitimate transactions

plt.figure(figsize=(9, 5))

# Log transformation helps visualize highly skewed amounts
df["Log_Amount"] = np.log1p(df["Amount"])

sns.boxplot(
    data=df,
    x="Class",
    y="Log_Amount"
)

plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Log Transformed Transaction Amount")

plt.tight_layout()
plt.show()



# Convert elapsed seconds into an approximate hour of the day
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)

# Calculate fraudulent transactions per hour
fraud_by_hour = df[df["Class"] == 1].groupby("Hour").size()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=fraud_by_hour.index,
    y=fraud_by_hour.values
)

plt.title("Fraudulent Transactions by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Fraudulent Transactions")

plt.xticks(range(0, 24))
plt.tight_layout()
plt.show()




# Calculate total and fraudulent transactions per hour

hourly_analysis = df.groupby("Hour").agg(
    Total_Transactions=("Class", "count"),
    Fraud_Transactions=("Class", "sum")
)

# Calculate fraud percentage for each hour
hourly_analysis["Fraud_Rate"] = (
    hourly_analysis["Fraud_Transactions"] /
    hourly_analysis["Total_Transactions"]
) * 100

print("\nHourly Fraud Analysis:")
print(hourly_analysis.round(3))

# Visualize hourly fraud rate
plt.figure(figsize=(10, 5))

sns.barplot(
    x=hourly_analysis.index,
    y=hourly_analysis["Fraud_Rate"]
)

plt.title("Fraud Rate by Hour")
plt.xlabel("Elapsed Hour (24-hour cycle)")
plt.ylabel("Fraud Rate (%)")

plt.tight_layout()
plt.show()



