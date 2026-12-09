import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kurtosis
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

np.random.seed(21)
fs = 5000
t = np.arange(0, 1, 1 / fs)

# 1. Healthy bearing: shaft vibration at 25 Hz plus random noise
def healthy():
    return 0.8 * np.sin(2 * np.pi * 25 * t) + np.random.normal(0, 0.45, len(t))

# 2. Faulty bearing: same signal plus short impacts every 1/90 s
#    (each impact rings at 1200 Hz and dies out quickly)
def faulty():
    x = healthy()
    amp = np.random.uniform(0.4, 1.0)           # fault severity changes from signal to signal
    for k in range(90):
        s = int(k * fs / 90)
        n = min(60, len(t) - s)
        x[s:s + n] += amp * np.exp(-np.arange(n) / 8) * np.sin(2 * np.pi * 1200 * t[:n])
    return x

# 3. Create 80 signals of each type
sig = [healthy() for _ in range(80)] + [faulty() for _ in range(80)]
lab = [0] * 80 + [1] * 80

# 4. Plot one signal of each type
plt.figure(figsize=(10, 4))
plt.plot(t[:1000], sig[0][:1000], label="Healthy")
plt.plot(t[:1000], sig[80][:1000], label="Faulty", alpha=0.8)
plt.xlabel("Time (s)")
plt.ylabel("Acceleration")
plt.title("Bearing vibration (first 0.2 s)")
plt.legend()
plt.grid()
plt.show()

# 5. Feature extraction (time domain and frequency domain)
def features(x):
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    spec = np.abs(np.fft.rfft(x))
    freq = np.fft.rfftfreq(len(x), 1 / fs)
    high = spec[freq > 600].sum() / spec.sum()        # share of energy above 600 Hz
    return [np.mean(x), np.std(x), rms, peak, peak / rms, kurtosis(x), high]

names = ["Mean", "Std", "RMS", "Peak", "Crest", "Kurtosis", "HighFreqShare"]
df = pd.DataFrame([features(x) for x in sig], columns=names)
df["Label"] = lab

print("Feature averages per condition (0 = healthy, 1 = faulty):")
print(df.groupby("Label").mean().round(3).T)

# 6. Train and test an SVM classifier
X = df[names]
y = df["Label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=4, stratify=y)
model = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
model.fit(Xtr, ytr)
pred = model.predict(Xte)

print("\nTest accuracy:", round(accuracy_score(yte, pred), 4))
print("5-fold cross-validation accuracy:", np.round(cross_val_score(model, X, y, cv=5), 3))

# 7. Confusion matrix
cm = confusion_matrix(yte, pred)
print("Confusion matrix:")
print(cm)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Faulty"]).plot(cmap='Greens')
plt.title("Bearing fault detection (SVM)")
plt.show()

# 8. Which single feature separates the classes best? (depth-1 decision tree, 5-fold CV)
from sklearn.tree import DecisionTreeClassifier
print("\nSingle-feature accuracy (5-fold CV):")
single = {}
for c in names:
    single[c] = cross_val_score(DecisionTreeClassifier(max_depth=1, random_state=0), df[[c]], y, cv=5).mean()
for c, a in sorted(single.items(), key=lambda z: -z[1]):
    print(c, round(a, 3))
