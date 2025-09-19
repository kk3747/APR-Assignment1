# PCA on Iris dataset
# Requires: scikit-learn, pandas, matplotlib, numpy
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import pandas as pd

iris = datasets.load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df = pd.DataFrame(X_pca, columns=['PC1','PC2'])
df['species'] = [target_names[i] for i in y]
print("Explained variance ratio (first 2):", pca.explained_variance_ratio_)
print(df.head())

# Simple plot
for i, target in enumerate(target_names):
    plt.scatter(X_pca[y==i,0], X_pca[y==i,1], label=target, alpha=0.7)
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.legend(); plt.title('PCA of Iris (2 PCs)')
plt.show()
