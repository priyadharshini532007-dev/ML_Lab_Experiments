import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# 1. Load the Iris dataset (3 flower species, 4 measurements)
iris = load_iris()
X = iris.data
y = iris.target

# 2. Train and test split (70% / 30%)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=7, stratify=y)
print("Training samples:", len(Xtr), "| Testing samples:", len(Xte))

# 3. Train the Gaussian Naive Bayes classifier
nb = GaussianNB()
nb.fit(Xtr, ytr)

print("\nClass prior probabilities:", np.round(nb.class_prior_, 3))
print("Mean of each feature per class:")
print(np.round(nb.theta_, 2))

# 4. Predict labels and probabilities for unseen flowers
pred = nb.predict(Xte)
prob = nb.predict_proba(Xte)

print("\nFirst 6 test flowers: actual -> predicted, probabilities")
for i in range(6):
    print(iris.target_names[yte[i]], "->", iris.target_names[pred[i]], np.round(prob[i], 3))

# 5. Least confident predictions
conf = prob.max(axis=1)
low = np.argsort(conf)[:3]
print("\nLeast confident predictions:")
for i in low:
    print("actual:", iris.target_names[yte[i]], "| predicted:", iris.target_names[pred[i]],
          "| probabilities:", np.round(prob[i], 3))

# 6. Evaluation
print("\nAccuracy:", round(accuracy_score(yte, pred), 4))
print("\nClassification report:")
print(classification_report(yte, pred, target_names=iris.target_names))

cm = confusion_matrix(yte, pred)
print("Confusion matrix:")
print(cm)

ConfusionMatrixDisplay(cm, display_labels=iris.target_names).plot(cmap='Blues')
plt.title("Gaussian Naive Bayes - Iris")
plt.show()
