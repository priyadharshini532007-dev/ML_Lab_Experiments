import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# 1. Simulate 1500 steel rod lengths (target 250 mm)
np.random.seed(7)
rods = np.random.normal(250, 0.8, 1500)

# 2. Descriptive statistics
mean = np.mean(rods)
var = np.var(rods)
std = np.std(rods)
print("Mean (mm):", round(mean, 3))
print("Variance (mm^2):", round(var, 3))
print("Standard deviation (mm):", round(std, 3))

# 3. Tolerance limits: 250 +/- 2 mm
lsl = 248
usl = 252
bad = rods[(rods < lsl) | (rods > usl)]
print("\nOutside tolerance:", len(bad), "of", len(rods),
      "(" + str(round(100 * len(bad) / len(rods), 2)) + "%)")

# 4. Theoretical fraction outside the limits for a normal curve
p_out = norm.cdf(lsl, mean, std) + (1 - norm.cdf(usl, mean, std))
print("Theoretical % outside tolerance:", round(100 * p_out, 2))

# 5. How many rods fall within 1, 2 and 3 standard deviations
for k in [1, 2, 3]:
    inside = np.mean(np.abs(rods - mean) <= k * std)
    print("Within", k, "sigma:", round(100 * inside, 2), "%")

# 6. Process capability indices
cp = (usl - lsl) / (6 * std)
cpk = min(usl - mean, mean - lsl) / (3 * std)
print("\nCp  =", round(cp, 3))
print("Cpk =", round(cpk, 3))

# 7. Histogram with fitted normal curve and tolerance limits
plt.figure(figsize=(8, 5))
plt.hist(rods, bins=35, density=True, color='orange', edgecolor='black', alpha=0.7, label="Measured rods")
x = np.linspace(rods.min(), rods.max(), 300)
plt.plot(x, norm.pdf(x, mean, std), 'b-', linewidth=2, label="Fitted normal curve")
plt.axvline(lsl, color='red', linestyle='--', label="Lower limit 248 mm")
plt.axvline(usl, color='red', linestyle='--', label="Upper limit 252 mm")
plt.xlabel("Rod length (mm)")
plt.ylabel("Density")
plt.title("Steel Rod Length Distribution")
plt.legend()
plt.show()
