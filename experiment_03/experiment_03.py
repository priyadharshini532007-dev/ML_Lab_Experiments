import numpy as np
import matplotlib.pyplot as plt

# 1. A 2x2 transformation matrix
A = np.array([[4.0, 2.0],
              [1.0, 3.0]])

# 2. Eigenvalues and eigenvectors with NumPy
values, vectors = np.linalg.eig(A)
values = np.real(values)
vectors = np.real(vectors)

print("Matrix A:")
print(A)
print("\nEigenvalues:", np.round(values, 4))
print("\nEigenvectors (columns):")
print(np.round(vectors, 4))

# 3. Check A v = lambda v for every eigenvector
print("\nVERIFICATION  A v  and  lambda v")
for k in range(2):
    v = vectors[:, k]
    print("lambda =", round(values[k], 2), "| A v =", np.round(A @ v, 4),
          "| lambda v =", np.round(values[k] * v, 4))

# 4. Test vectors: 12 unit vectors around a circle
theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
test = np.array([np.cos(theta), np.sin(theta)])     # shape (2, 12)
out = A @ test

# 5. Find how much each test vector turned
ang_in = np.degrees(np.arctan2(test[1], test[0]))
ang_out = np.degrees(np.arctan2(out[1], out[0]))
turn = (ang_out - ang_in + 180) % 360 - 180

print("\nTEST VECTORS (angle before, angle after, change, length ratio)")
for k in range(12):
    ratio = np.linalg.norm(out[:, k]) / np.linalg.norm(test[:, k])
    print(round(ang_in[k], 1), round(ang_out[k], 1), round(turn[k], 1), round(ratio, 3))

# 6. Plot: circle of inputs (blue) becomes an ellipse (red)
plt.figure(figsize=(7, 7))
plt.plot(test[0], test[1], 'b.-', label="Original unit vectors")
plt.plot(out[0], out[1], 'r.-', label="After transformation")
for k in range(2):
    d = vectors[:, k]
    plt.plot([-6 * d[0], 6 * d[0]], [-6 * d[1], 6 * d[1]], 'g--',
             label="Eigen-direction, lambda = " + str(round(values[k], 1)))
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.axis('equal')
plt.xlim(-6, 6)
plt.ylim(-6, 6)
plt.grid()
plt.legend()
plt.title("Eigenvectors of A = [[4, 2], [1, 3]]")
plt.show()
