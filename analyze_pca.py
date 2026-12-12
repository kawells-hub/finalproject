
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

RANDOM_STATE = 42

X = pd.read_pickle("X_trill.pkl")
metadata = pd.read_csv("metadata.csv")
y = metadata["label"].to_numpy()

# Reproduce the original train-test split.
train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE
)

X_train = X.iloc[train_idx]

# Standardize using training data only.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Compute principal components.
pca = PCA(
    n_components=400,
    svd_solver="randomized",
    random_state=RANDOM_STATE
)

pca.fit(X_train_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

print("===== PCA EXPLAINED VARIANCE =====")

for k in [10, 25, 50, 100, 200, 300, 400]:
    print(
        f"{k:3d} components: "
        f"{cumulative[k - 1]:.4%}"
    )

# Save the numerical results.
pd.DataFrame({
    "Component": np.arange(1, len(explained) + 1),
    "Explained Variance": explained,
    "Cumulative Explained Variance": cumulative
}).to_csv("pca_variance.csv", index=False)

# Generate cumulative explained variance plot.
plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(1, len(cumulative) + 1),
    cumulative * 100
)

for k in [25, 50, 100, 200]:
    plt.scatter(k, cumulative[k - 1] * 100)

    plt.annotate(
        f"{k}: {cumulative[k - 1]:.1%}",
        (k, cumulative[k - 1] * 100),
        xytext=(5, -15),
        textcoords="offset points"
    )

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA Explained Variance of TRILL Embeddings")
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("pca_variance.png", dpi=300)
plt.show()
