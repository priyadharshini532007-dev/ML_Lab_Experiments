import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

np.random.seed(11)

# 1. Samples from three distributions
die = np.random.randint(1, 7, 6000)            # discrete uniform: dice rolls 1 to 6
marks = np.random.normal(65, 12, 6000)         # normal: exam marks, mean 65, sd 12
bad = np.random.binomial(15, 0.3, 6000)        # binomial: defective items in a batch of 15, p = 0.3

# 2. Sample means and standard deviations vs theory
print("Dice mean:", round(die.mean(), 3), "| theory 3.5")
print("Marks mean:", round(marks.mean(), 3), "| theory 65")
print("Marks std:", round(marks.std(), 3), "| theory 12")
print("Defective mean:", round(bad.mean(), 3), "| theory 15 x 0.3 = 4.5")
print("Defective std:", round(bad.std(), 3), "| theory", round(np.sqrt(15 * 0.3 * 0.7), 3))

# 3. Observed frequency vs theoretical probability for the dice
print("\nDICE: face, observed, theory")
for f in range(1, 7):
    print(f, round(np.mean(die == f), 4), round(1 / 6, 4))

# 4. Observed vs theoretical probability for the binomial
print("\nBINOMIAL: k, observed, theory")
for k in range(0, 9):
    print(k, round(np.mean(bad == k), 4), round(binom.pmf(k, 15, 0.3), 4))

# 5. Probability that marks are above 80 (theory vs sample)
print("\nP(marks > 80): theory", round(1 - norm.cdf(80, 65, 12), 4),
      "| sample", round(np.mean(marks > 80), 4))

# 6. Effect of sample size on the dice experiment
print("\nEFFECT OF SAMPLE SIZE (dice, probability of rolling a 6)")
for n in [30, 300, 3000, 30000]:
    r = np.random.randint(1, 7, n)
    print("n =", n, "->", round(np.mean(r == 6), 4), "| theory 0.1667")

# 7. Plots
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
ax[0, 0].hist(die, bins=np.arange(0.5, 7.5, 1), density=True, color='teal', edgecolor='black')
ax[0, 0].axhline(1 / 6, color='red', linestyle='--')
ax[0, 0].set_title("Dice rolls (discrete uniform)")

ax[0, 1].hist(marks, bins=30, density=True, color='purple', edgecolor='black', alpha=0.7)
x = np.linspace(20, 110, 200)
ax[0, 1].plot(x, norm.pdf(x, 65, 12), 'r-')
ax[0, 1].set_title("Exam marks (normal)")

k = np.arange(0, 16)
ax[1, 0].hist(bad, bins=np.arange(-0.5, 16.5, 1), density=True, color='salmon', edgecolor='black')
ax[1, 0].plot(k, binom.pmf(k, 15, 0.3), 'ko-')
ax[1, 0].set_title("Defective items (binomial n = 15, p = 0.3)")

small = np.random.normal(65, 12, 50)
ax[1, 1].hist(small, bins=10, density=True, alpha=0.6, label="50 samples")
ax[1, 1].hist(marks, bins=30, density=True, alpha=0.4, label="6000 samples")
ax[1, 1].plot(x, norm.pdf(x, 65, 12), 'r-')
ax[1, 1].legend()
ax[1, 1].set_title("Effect of sample size")
plt.tight_layout()
plt.show()
