# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

# 1. Create Smartphone Dataset
# Each phone has battery capacity, RAM and price
data = {
    'Phone': ['Nova', 'Orbit', 'Pulse', 'Quark', 'Zenith', 'Vega'],
    'Battery': [4000, 5000, 4500, 6000, 3500, 5500],
    'RAM': [4, 8, 6, 12, 4, 8],
    'Price': [12, 20, 16, 30, 10, 25]
}

# Convert the dataset into a DataFrame
df = pd.DataFrame(data)

print("PHONE DATASET")
print(df)

# 2. Represent each phone as a 3D vector [Battery, RAM, Price]
phones = df[['Battery', 'RAM', 'Price']].values

print("\nPHONE VECTORS")
for i in range(len(phones)):
    print(df['Phone'][i], ":", phones[i])

# 3. 2D Scatter Plot (Battery vs Price)
plt.figure(figsize=(7, 5))
plt.scatter(df['Battery'], df['Price'], color='green')

# Label each point with the phone name
for i in range(len(df)):
    plt.text(df['Battery'][i] + 40, df['Price'][i], df['Phone'][i])

plt.xlabel("Battery (mAh)")
plt.ylabel("Price (thousand Rs)")
plt.title("2D Scatter Plot of Phones")
plt.grid()
plt.show()

# 4. 3D Scatter Plot (Battery, RAM, Price)
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df['Battery'], df['RAM'], df['Price'], color='red', s=50)

for i in range(len(df)):
    ax.text(df['Battery'][i], df['RAM'][i], df['Price'][i], df['Phone'][i])

ax.set_xlabel("Battery (mAh)")
ax.set_ylabel("RAM (GB)")
ax.set_zlabel("Price (thousand Rs)")
ax.set_title("3D Scatter Plot of Phones")
plt.show()

# 5. Euclidean distance between every pair of phones
print("\nEUCLIDEAN DISTANCES (raw values)")
pairs = []
for (i, j) in combinations(range(len(phones)), 2):
    dist = np.linalg.norm(phones[i] - phones[j])
    pairs.append((dist, df['Phone'][i], df['Phone'][j]))
    print(df['Phone'][i], "-", df['Phone'][j], ":", round(dist, 2))

# 6. Most similar and most dissimilar pairs
near = min(pairs)
far = max(pairs)
print("\nMOST SIMILAR PAIR:", near[1], "and", near[2], "| Distance:", round(near[0], 2))
print("MOST DISSIMILAR PAIR:", far[1], "and", far[2], "| Distance:", round(far[0], 2))

# 7. Effect of scaling: battery (in thousands) dominates the raw distance,
# so convert every feature to the 0-1 range and compare again
scaled = (phones - phones.min(axis=0)) / (phones.max(axis=0) - phones.min(axis=0))
print("\nEUCLIDEAN DISTANCES (min-max scaled)")
spairs = []
for (i, j) in combinations(range(len(scaled)), 2):
    spairs.append((np.linalg.norm(scaled[i] - scaled[j]), df['Phone'][i], df['Phone'][j]))
near_s = min(spairs)
far_s = max(spairs)
print("MOST SIMILAR PAIR:", near_s[1], "and", near_s[2], "| Distance:", round(near_s[0], 3))
print("MOST DISSIMILAR PAIR:", far_s[1], "and", far_s[2], "| Distance:", round(far_s[0], 3))

# 8. Effect of adding one more feature (camera megapixels)
A = np.array([4000, 4, 12])      # Nova
B = np.array([4500, 6, 16])      # Pulse
before = np.linalg.norm(A - B)

A4 = np.append(A, 48)            # Nova camera = 48 MP
B4 = np.append(B, 64)            # Pulse camera = 64 MP
after = np.linalg.norm(A4 - B4)

print("\nEFFECT OF ADDING A FEATURE (Nova vs Pulse)")
print("Distance with 3 features:", round(before, 2))
print("Distance with 4 features:", round(after, 2))
