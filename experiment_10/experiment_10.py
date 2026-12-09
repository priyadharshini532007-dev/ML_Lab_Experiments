import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Load the handwritten digits dataset (8 x 8 images, 10 classes)
digits = load_digits()
X = digits.data
y = digits.target
print("Dataset shape:", X.shape, "| classes:", len(np.unique(y)))
print("Pixel value range:", X.min(), "to", X.max())

# 2. Split into training and testing sets
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=5, stratify=y)

# 3. Standardize (fitted on training data only)
sc = StandardScaler()
Xtr_s = sc.fit_transform(Xtr)
Xte_s = sc.transform(Xte)

# 4. PCA keeping 90% of the variance
pca = PCA(n_components=0.90)
Xtr_p = pca.fit_transform(Xtr_s)
Xte_p = pca.transform(Xte_s)
print("\nPCA components kept for 90% variance:", pca.n_components_, "of 64")
print("Variance explained by first 3 components:", np.round(pca.explained_variance_ratio_[:3], 4))

# 5. Train two models: with and without PCA
m_full = LogisticRegression(max_iter=3000).fit(Xtr_s, ytr)
m_pca = LogisticRegression(max_iter=3000).fit(Xtr_p, ytr)

p_full = m_full.predict(Xte_s)
p_pca = m_pca.predict(Xte_p)
prob = m_pca.predict_proba(Xte_p)

# 6. Evaluation
def report(name, p):
    print(name, "| accuracy:", round(accuracy_score(yte, p), 4),
          "| precision:", round(precision_score(yte, p, average='macro'), 4),
          "| recall:", round(recall_score(yte, p, average='macro'), 4))

print("\nMODEL COMPARISON")
report("All 64 pixels  ", p_full)
report("PCA components ", p_pca)

print("\nFirst 5 test digits: actual, predicted, confidence")
for i in range(5):
    print(yte[i], p_pca[i], round(prob[i].max(), 3))

# 7. Confusion matrix of the PCA model and a few sample images
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
cm = confusion_matrix(yte, p_pca)
ConfusionMatrixDisplay(cm).plot(ax=ax[0], cmap='Purples', colorbar=False)
ax[0].set_title("Confusion matrix (PCA + Logistic Regression)")

cum = np.cumsum(PCA().fit(Xtr_s).explained_variance_ratio_)
ax[1].plot(range(1, 65), cum, 'o-', markersize=3)
ax[1].axhline(0.90, color='red', linestyle='--')
ax[1].set_xlabel("Number of components")
ax[1].set_ylabel("Cumulative explained variance")
ax[1].set_title("PCA variance curve")
ax[1].grid()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 2))
for i in range(8):
    plt.subplot(1, 8, i + 1)
    plt.imshow(Xte[i].reshape(8, 8), cmap='gray_r')
    plt.title(str(p_pca[i]))
    plt.axis('off')
plt.suptitle("Predicted labels for sample test images")
plt.show()
