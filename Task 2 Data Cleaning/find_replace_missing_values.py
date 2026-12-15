
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dirty-customers.csv")

print("Original Dataset Shape:", df.shape)


# ==========================================
# 2. IDENTIFY ACTUAL NULL VALUES
# ==========================================

actual_nulls = df.isnull().sum()


# ==========================================
# 3. IDENTIFY TEXT PLACEHOLDERS
# ==========================================

placeholders = ["none", "null", "n/a", "na", ""]

placeholder_counts = {}

for column in df.columns:
    placeholder_counts[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(placeholders)
        .sum()
    )


# ==========================================
# 4. IDENTIFY SPECIAL MISSING VALUES
# ==========================================

# Count -999 and '-' in spend
spend_text = df["spend"].astype("string").str.strip()

minus_999_count = spend_text.eq("-999").sum()
dash_count = spend_text.eq("-").sum()

print("\nSPECIAL MISSING VALUES:")
print("-999 values:", minus_999_count)
print("Dash (-) values:", dash_count)


# ==========================================
# 5. CREATE INITIAL MISSING VALUES REPORT
# ==========================================

report = pd.DataFrame({
    "Actual Nulls": actual_nulls,
    "Text Placeholders": pd.Series(placeholder_counts)
})

print("\nINITIAL MISSING VALUES REPORT:")
print(report)

print("\nTotal actual null values:", actual_nulls.sum())
print("Total text placeholders:", sum(placeholder_counts.values()))


# ==========================================
# 6. STANDARDIZE ALL MISSING VALUES
# ==========================================

# Replace text placeholders with NaN
df.replace(
    placeholders,
    np.nan,
    inplace=True,
    regex=False
)

# Replace special missing-value codes in spend
df["spend"] = df["spend"].replace(
    ["-999", "-"],
    np.nan
)

# Verify missing values after standardization
print("\nMISSING VALUES AFTER STANDARDIZATION:")
print(df.isnull().sum())

print("\nTotal missing values after standardization:")
print(df.isnull().sum().sum())


# ==========================================
# 7. FINAL VERIFICATION
# ==========================================

print("\nDATASET SHAPE AFTER STANDARDIZATION:")
print(df.shape)

print("\nREMAINING TEXT PLACEHOLDERS:")

for column in df.columns:
    remaining = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(placeholders)
        .sum()
    )

    if remaining > 0:
        print(column, ":", remaining)

print("\nMISSING VALUE STANDARDIZATION COMPLETED!")


print(df.head(20))


# ==========================================
# MEDIAN IMPUTATION FOR SPEND
# ==========================================

# 1. Convert spend into numeric datatype
df["spend"] = (
    df["spend"]
    .astype("string")
    .str.replace(r"[^0-9.\-]", "", regex=True)
)

df["spend"] = pd.to_numeric(
    df["spend"],
    errors="coerce"
)

# 2. Count missing values before imputation
missing_before = df["spend"].isnull().sum()

print("Missing spend values before imputation:", missing_before)

# 3. Calculate median
spend_median = df["spend"].median()

print("Median Spend:", spend_median)

# 4. Fill missing values with median
df["spend"] = df["spend"].fillna(spend_median)

# 5. Verify results
missing_after = df["spend"].isnull().sum()

print("\nMissing spend values after imputation:", missing_after)

print("Spend datatype:", df["spend"].dtype)

print("\nUpdated Spend Summary:")
print(df["spend"].describe())




print(df.head(20))
df.to_csv("customers_after_missing_values.csv", index=False)
