import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv('customer_data.csv')
print("Sample Data:\n")
print(data)

# Select RFM features
features = ['Recency', 'Frequency', 'Monetary']
X = data[features]

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertia = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Elbow plot (auto-closes after 3 seconds)
plt.figure(figsize=(8, 4))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show(block=False)
plt.pause(3)
plt.close()

# Choose k = 3 (update as needed)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
data['Cluster'] = kmeans.fit_predict(X_scaled)

# Print results
print("\nClustered Customer Data:\n")
print(data)

print("\nCluster Summary (Average RFM by Cluster):\n")
print(data.groupby('Cluster')[features].mean().round(2))

# Visualize clusters
sns.pairplot(data, hue='Cluster', vars=features, palette='bright')
plt.suptitle('Customer Segments Based on RFM', y=1.02)
plt.show()

