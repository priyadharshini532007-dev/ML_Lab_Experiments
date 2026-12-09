import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load the Wine dataset (178 samples, 13 chemical features, 3 wine classes)
wine = load_wine()
X = wine.data
y = wine.target
print("Data shape:", X.shape)

# 2. Standardize every feature (mean 0, standard deviation 1)
Xs = StandardScaler().fit_transform(X)

# 3. Covariance matrix and its eigen-decomposition (manual PCA)
cov = np.cov(Xs.T)
vals, vecs = np.linalg.eigh(cov)
order = np.argsort(vals)[::-1]
vals = vals[order]
vecs = vecs[:, order]

ratio = vals / vals.sum()
print("\nCovariance matrix shape:", cov.shape)
print("\nFirst 5 eigenvalues:", np.round(vals[:5], 3))
print("Explained variance ratio (first 5):", np.round(ratio[:5], 4))
print("Cumulative variance (first 5):", np.round(np.cumsum(ratio)[:5], 4))

# 4. Project onto the first two components
Z = Xs @ vecs[:, :2]

# 5. Check against scikit-learn
pca = PCA(n_components=2)
Zs = pca.fit_transform(Xs)
print("\nscikit-learn variance ratio:", np.round(pca.explained_variance_ratio_, 4))
print("Components needed for 90% variance:", int(np.argmax(np.cumsum(ratio) >= 0.90)) + 1)

# 6. Plots: 2D projection and cumulative explained variance
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for c in range(3):
    ax[0].scatter(Z[y == c, 0], Z[y == c, 1], label=wine.target_names[c])
ax[0].set_xlabel("PC1 (" + str(round(ratio[0] * 100, 1)) + "%)")
ax[0].set_ylabel("PC2 (" + str(round(ratio[1] * 100, 1)) + "%)")
ax[0].set_title("Wine data projected on two principal components")
ax[0].legend()
ax[0].grid()

ax[1].plot(range(1, 14), np.cumsum(ratio), 'o-')
ax[1].axhline(0.90, color='red', linestyle='--')
ax[1].set_xlabel("Number of components")
ax[1].set_ylabel("Cumulative explained variance")
ax[1].set_title("Cumulative explained variance")
ax[1].grid()
plt.tight_layout()
plt.show()
