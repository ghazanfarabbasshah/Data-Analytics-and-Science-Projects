import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------Importing excel file into python in data frame----------------
df=pd.read_excel("retail_sales.xlsx")

# -------------------Correlation Matrix----------------------------
numeric_columns=["Quantity","UnitPrice","ItemsInCart","TotalPrice"]
correlation_matrix=df[numeric_columns].corr()
print("\nCorrelation Matrix")
print(correlation_matrix.round(2))

# Graph for correlation matrix
# Correlation Heatmap

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Numerical Variables")

plt.tight_layout()
plt.show()


# ----------------------------Payment Method Analysis--------------------------------
# Counts Each Payment Used for 
payment_counts = df["PaymentMethod"].value_counts()
print("\nPayment Method Distribution:")
print(payment_counts)

# Payment Method Distribution Chart
plt.figure(figsize=(8, 6))

payment_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Payment Method Distribution")
plt.ylabel("")

plt.tight_layout()
plt.show()