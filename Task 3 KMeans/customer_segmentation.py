import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_excel("retail_sales.xlsx")

# -----------------------Finding Reference Date--------------------
reference_date = df["Date"].max() + pd.Timedelta(days=1)

print("Reference Date:", reference_date)


# RFM Analysis
rfm = df.groupby("CustomerID").agg({
    "Date": lambda x: (reference_date - x.max()).days,
    "OrderID": "count",
    "TotalPrice": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]
print("\nRFM Analysis:")
print(rfm.head(10))


# Feature Selection
rfm_features = rfm[["Recency", "Frequency", "Monetary"]]

# Feature Scaling
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_features)

print("\nScaled RFM Data:")
print(rfm_scaled[:10])


# Elbow Method to find number of clusters

wcss = []

for i in range(1, 11):

    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)

    kmeans.fit(rfm_scaled)

    wcss.append(kmeans.inertia_)

print("WCSS Values:")
print(wcss)


# Graph for Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker="o")

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.xticks(range(1, 11))
plt.grid(True)

plt.show()

# Apply K-Means with 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nCustomer Segments:")
print(rfm.head(10))

# calculate the average Recency, Frequency, and Monetary values for each cluster.
cluster_analysis = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean"
})

print("\nCluster Analysis:")
print(cluster_analysis)

# Numbers of Customers in each cluster
print("\nNumber of Customers in Each Cluster:")
print(rfm["Cluster"].value_counts().sort_index())
# Visualize Customer Segments
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Cluster",
    palette="Set1",
    s=80
)

plt.title("Customer Segmentation")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value")
plt.show()