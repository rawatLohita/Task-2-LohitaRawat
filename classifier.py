import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------
# 1. Load and peek at the data
# ---------------------------------------------------------

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["species"] = pd.Categorical.from_codes(data.target, data.target_names)

print("First few rows:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nClass distribution:\n{df['species'].value_counts()}")
print(f"\nAny nulls? {df.isnull().sum().sum()}")


# ---------------------------------------------------------
# 2. Split into train / test
# ---------------------------------------------------------

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y        # keeps class ratios balanced in both splits
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")


# ---------------------------------------------------------
# 3. Train a KNN classifier
# ---------------------------------------------------------
# KNN is a good first pick — simple, no assumptions about data distribution,
# and easy to tune via k.

k = 5
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

print(f"\nModel trained  →  KNeighborsClassifier  (k={k})")


# ---------------------------------------------------------
# 4. Evaluate on the test set
# ---------------------------------------------------------

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {acc:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ---------------------------------------------------------
# 5. Confusion matrix — easier to read as a heatmap
# ---------------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=data.target_names)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names,
    linewidths=0.5,
    ax=ax
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
ax.set_title(f"Confusion Matrix  (KNN, k={k})", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("\nPlot saved → confusion_matrix.png")


# ---------------------------------------------------------
# 6. Quick experiment: try different values of k
# ---------------------------------------------------------

print("\nAccuracy for different k values:")
print(f"{'k':>4}  {'Accuracy':>10}")
print("-" * 18)

for k_val in range(1, 16):
    m = KNeighborsClassifier(n_neighbors=k_val)
    m.fit(X_train, y_train)
    score = accuracy_score(y_test, m.predict(X_test))
    marker = " ← best" if score == acc and k_val == k else ""
    print(f"{k_val:>4}  {score:>9.2%}{marker}")
