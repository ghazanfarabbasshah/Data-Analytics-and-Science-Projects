import pandas as pd
df=pd.read_csv("dirty-customers.csv")

print("Number of Rows and Columns are:",df.shape)
print(df.info())
print(df.describe(include="all"))

# Data Quality Report

# 1. Missing values in each column
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Missing value percentages
print("\nMissing Value Percentage:")
print((df.isnull().sum() / len(df) * 100).round(2))

# 3. Exact duplicate rows
print("\nExact Duplicate Rows:")
print(df.duplicated().sum())

# 4. Duplicate customer IDs
print("\nDuplicate Customer IDs:")
print(df["customer_id"].duplicated().sum())

# 5. Unique values in each column
print("\nUnique Values:")
for column in df.columns:
    print(f"{column}: {df[column].nunique()}")

# 6. Sample values from each column
print("\nSample Values:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].unique()[:10])
