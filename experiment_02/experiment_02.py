import numpy as np
import matplotlib.pyplot as plt

# 1. A triangle defined by 3 corner points (columns are x and y)
pts = np.array([[1, 1],
                [4, 1],
                [2.5, 4],
                [1, 1]])          # first point repeated to close the shape

# 2. Transformation matrices
ang = np.radians(30)
R = np.array([[np.cos(ang), -np.sin(ang)],
              [np.sin(ang),  np.cos(ang)]])       # rotation by 30 degrees
S = np.array([[1.5, 0],
              [0, 0.5]])                          # scale x by 1.5, y by 0.5
F = np.array([[-1, 0],
              [0,  1]])                           # reflection about the Y-axis
H = np.array([[1, 0],
              [0.5, 1]])                          # vertical shear (y changes with x)

# 3. Apply each matrix: new_point = M @ point (done for all points with pts @ M.T)
rot = pts @ R.T
sca = pts @ S.T
ref = pts @ F.T
she = pts @ H.T

print("Original points:\n", pts)
print("\nRotated (30 deg):\n", np.round(rot, 3))
print("\nScaled (1.5, 0.5):\n", sca)
print("\nReflected (Y-axis):\n", ref)
print("\nSheared (0.5):\n", she)

# 4. Compare side lengths and area (shoelace formula) of every shape
def sides(p):
    return np.round(np.linalg.norm(np.diff(p, axis=0), axis=1), 3)

def area(p):
    x, y = p[:-1, 0], p[:-1, 1]
    return round(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))), 3)

print("\nSIDE LENGTHS AND AREA")
for name, p in [("Original", pts), ("Rotation", rot), ("Scaling", sca),
                ("Reflection", ref), ("Shear", she)]:
    print(name, "| sides:", sides(p), "| area:", area(p))

# 5. Plot original (blue) and transformed (red) shapes
fig, ax = plt.subplots(2, 2, figsize=(9, 8))
items = [("Rotation 30 deg", rot), ("Scaling (1.5, 0.5)", sca),
         ("Reflection (Y-axis)", ref), ("Shear (0.5)", she)]
for a, (title, new) in zip(ax.ravel(), items):
    a.plot(pts[:, 0], pts[:, 1], 'b-o', label="Original")
    a.plot(new[:, 0], new[:, 1], 'r-o', label=title)
    a.axhline(0, color='black', linewidth=0.5)
    a.axvline(0, color='black', linewidth=0.5)
    a.set_title(title)
    a.set_aspect('equal')
    a.grid(True)
    a.legend()
plt.tight_layout()
plt.show()

# 6. Try other angles and scale factors on the point (4, 1)
print("\nEFFECT OF CHANGING PARAMETERS ON THE POINT (4, 1)")
for deg in [0, 45, 90, 180]:
    t = np.radians(deg)
    M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    print("Rotate", deg, "deg ->", np.round(M @ np.array([4, 1]), 3))
for k in [0.5, 1, 2, 3]:
    print("Scale both axes by", k, "->", k * np.array([4, 1]))
