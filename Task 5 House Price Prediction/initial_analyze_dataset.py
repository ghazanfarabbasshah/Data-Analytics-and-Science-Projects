import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("Housing.csv")

# 1. Check dataset dimensions
print("Dataset Shape:", df.shape)

# 2. Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# 3. Check column names and data types
print("\nDataset Information:")
print(df.info())

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Describtion of columns
print("Column Description:\n",df.describe())

# Graph of Price distribution
plt.figure(figsize=(9, 5))

sns.histplot(df["price"], bins=30, kde=True)

plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")

plt.show()

# Graph of Relationship between area and price
plt.figure(figsize=(9, 5))

sns.scatterplot(data=df, x="area", y="price")

plt.title("House Area vs Price")
plt.xlabel("Area")
plt.ylabel("Price")

plt.show()

# Correlation
numerical_corr = df.select_dtypes(include="number").corr()
print(numerical_corr["price"].sort_values(ascending=False))

# Graph for correlation
plt.figure(figsize=(9, 6))

sns.heatmap(numerical_corr, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap")
plt.show()

# Correlation in text
# Calculate correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Display all correlation values
print("\nComplete Correlation Matrix:")
print(correlation_matrix.to_string())


# Seven Categorical Columns
for col in df.select_dtypes(include="object").columns:
    print(f"\n{col}:")
    print(df[col].value_counts())


# For Average price of each categoriacl column Yes and No, Furnished unfurnished and semifurnished
categorical_columns = df.select_dtypes(include="object").columns
for col in categorical_columns:
    print(f"\nAverage price by {col}:")
    print(df.groupby(col)["price"].mean().round(0))