import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# 1. Sampling settings: 2000 Hz for 2 seconds
fs = 2000
t = np.arange(0, 2, 1 / fs)

# 2. Clean signal with three tones: 30 Hz, 80 Hz and 200 Hz
clean = (2.0 * np.sin(2 * np.pi * 30 * t) +
         1.0 * np.sin(2 * np.pi * 80 * t) +
         0.6 * np.sin(2 * np.pi * 200 * t))

# 3. Add noise (standard deviation 1.5)
np.random.seed(3)
noisy = clean + np.random.normal(0, 1.5, len(t))

# 4. Signal-to-noise ratio
snr = 10 * np.log10(np.mean(clean ** 2) / np.mean((noisy - clean) ** 2))
print("Signal to noise ratio (dB):", round(snr, 2))

# 5. FFT (single-sided amplitude spectrum)
def spectrum(x):
    mag = np.abs(np.fft.rfft(x)) * 2 / len(x)
    return np.fft.rfftfreq(len(x), 1 / fs), mag

f, mag_clean = spectrum(clean)
f, mag_noisy = spectrum(noisy)

# 6. Find the dominant peaks automatically
def top_peaks(mag, thr):
    idx, _ = find_peaks(mag, height=thr)
    return f[idx], np.round(mag[idx], 3)

print("\nPeaks in clean spectrum (Hz, amplitude):", top_peaks(mag_clean, 0.3))
print("Peaks in noisy spectrum (Hz, amplitude):", top_peaks(mag_noisy, 0.3))

# 7. Time-domain plot (first 0.2 s)
plt.figure(figsize=(10, 4))
plt.plot(t[:400], noisy[:400], label="Noisy", color='gray')
plt.plot(t[:400], clean[:400], label="Clean", color='red')
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Time domain (first 0.2 s)")
plt.legend()
plt.grid()
plt.show()

# 8. Frequency-domain plot
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(f, mag_clean, color='blue')
ax[0].set_title("Spectrum of the clean signal")
ax[1].plot(f, mag_noisy, color='orange')
ax[1].set_title("Spectrum of the noisy signal")
ax[1].set_xlabel("Frequency (Hz)")
for a in ax:
    a.set_xlim(0, 300)
    a.set_ylabel("Amplitude")
    a.grid()
plt.tight_layout()
plt.show()
