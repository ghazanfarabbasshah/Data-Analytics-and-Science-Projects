import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------Importing excel file into python in data frame----------------
df=pd.read_excel("retail_sales.xlsx")


# --------------------------------Customer Purchasing Behaviour-------------------------
# Find Most Frequent Customers
customer_orders=df.groupby("CustomerID")["OrderID"].count()
customer_orders=customer_orders.sort_values(ascending=False)
print("\nTop 10 Customers by Purchasing")
print(customer_orders.head(10))

# ------------------------------Product Selling Behaviour--------------------------------------
# Top 10 Best-Selling Products
top_products = df.groupby("Product")["Quantity"].sum()
top_products = top_products.sort_values(ascending=False).head(10)
print("\nTop 10 Best-Selling Products:")
print(top_products)


# Graph for Products Sold
plt.figure(figsize=(10, 6))

top_products.plot(kind="bar", color="steelblue")

plt.title("Best-Selling Products")
plt.xlabel("Product")
plt.ylabel("Total Quantity Sold")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()

# Revenue by Product
product_revenue = df.groupby("Product")["TotalPrice"].sum()
product_revenue = product_revenue.sort_values(ascending=False)
print("\nTop 10 Products by Revenue:")
print(product_revenue.head(10).round(2))


# Graph for Revenue by Products
plt.figure(figsize=(10, 6))

product_revenue.head(10).plot(kind="bar", color="seagreen")

plt.title("Products by Revenue")
plt.xlabel("Product")
plt.ylabel("Total Revenue")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()