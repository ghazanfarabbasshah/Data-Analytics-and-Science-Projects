import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------Importing excel file into python in data frame----------------
df=pd.read_excel("retail_sales.xlsx")
# df.info()

# ----------------------------------- Descritive Analysis -------------------------------------
numeric_column=["Quantity","UnitPrice","ItemsInCart","TotalPrice"]

print("\nMean:")
print(df[numeric_column].mean().round(2))

print("\nMedian:")
print(df[numeric_column].median().round(2))

print("\nMode:")
print(df[numeric_column].mode().iloc[0])

print("\nStandard Deviation :")
print(df[numeric_column].std())


# --------------------Analyze monthly and quartly sales trend--------------------------------

# Monthly Trend
df["Month"] = df["Date"].dt.to_period("M")
monthly_sales = df.groupby("Month")["TotalPrice"].sum()
print("\nMonthly Sales:")
print(monthly_sales)


# Graph for monthly sales
plt.figure(figsize=(12, 5))
monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales Revenue")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()



# Quarterly Sales Trend
df["Quarter"] = df["Date"].dt.to_period("Q")
quarterly_sales = df.groupby("Quarter")["TotalPrice"].sum()
print("\nQuarterly Sales:")
print(quarterly_sales.round(2))

# Graph for quarterly sales
plt.figure(figsize=(12, 5))
quarterly_sales.plot(kind="line", marker="o")

plt.title("Quarterly Sales Trend")
plt.xlabel("Quarter")
plt.ylabel("Total Sales Revenue")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()



