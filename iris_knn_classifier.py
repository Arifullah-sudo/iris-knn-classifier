# Project 2: Data Classification Using AI
# Pipeline: Iris Dataset → Feature Scaling → Train/Test Split → KNN → Confusion Matrix + F1 Score

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

# ─────────────────────────────────────────────
# STEP 1: LOAD & UNDERSTAND THE DATASET
# ─────────────────────────────────────────────
iris = load_iris()
X = iris.data        # Features: sepal length, sepal width, petal length, petal width
y = iris.target      # Labels: 0=Setosa, 1=Versicolor, 2=Virginica

df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in y]

print("=" * 55)
print("         IRIS DATASET — OVERVIEW")
print("=" * 55)
print(f"Total Samples  : {X.shape[0]}")
print(f"Features       : {X.shape[1]}")
print(f"Classes        : {list(iris.target_names)}")
print("\nFirst 5 rows:")
print(df.head())
print("\nClass distribution:")
print(df["species"].value_counts())

# ─────────────────────────────────────────────
# STEP 2: FEATURE SCALING (StandardScaler)
# Normalizes features to mean=0, variance=1
# so KNN distance metric isn't biased by scale
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─────────────────────────────────────────────
# STEP 3: TRAIN / TEST SPLIT (80% / 20%)
# Shuffle=True removes order bias
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# ─────────────────────────────────────────────
# STEP 4: FIND OPTIMAL K (Elbow Method)
# Tests K=1 to 20, picks K with lowest error
# ─────────────────────────────────────────────
error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = k_range[np.argmin(error_rates)]
print(f"\nOptimal K (Elbow Method) : {optimal_k}")

# ─────────────────────────────────────────────
# STEP 5: TRAIN FINAL KNN MODEL
# Instantiate → Fit → Predict (3-step sklearn pattern)
# ─────────────────────────────────────────────
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# ─────────────────────────────────────────────
# STEP 6: OUTPUT VALIDATION
# Accuracy, F1 Score, Confusion Matrix
# ─────────────────────────────────────────────
acc = accuracy_score(y_test, predictions)
f1  = f1_score(y_test, predictions, average="weighted")
cm  = confusion_matrix(y_test, predictions)

print("\n" + "=" * 55)
print("         MODEL PERFORMANCE REPORT")
print("=" * 55)
print(f"Accuracy  : {acc * 100:.2f}%")
print(f"F1 Score  : {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

# ─────────────────────────────────────────────
# STEP 7: VISUALIZATIONS
# 4 plots: Elbow curve, Confusion Matrix,
# Feature distributions, Decision boundary (2D)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Project 2: KNN Classification on Iris Dataset", fontsize=16, fontweight="bold")

# — Plot 1: Elbow Curve (Optimal K)
axes[0, 0].plot(k_range, error_rates, marker="o", color="#1a3a6b", linewidth=2)
axes[0, 0].axvline(x=optimal_k, color="#e84a27", linestyle="--", label=f"Optimal K={optimal_k}")
axes[0, 0].scatter([optimal_k], [error_rates[optimal_k - 1]], color="#e84a27", s=120, zorder=5)
axes[0, 0].set_title("Elbow Curve — Choosing Optimal K", fontweight="bold")
axes[0, 0].set_xlabel("K Value")
axes[0, 0].set_ylabel("Error Rate")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# — Plot 2: Confusion Matrix
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    ax=axes[0, 1],
    linewidths=0.5,
)
axes[0, 1].set_title("Confusion Matrix (TP / FP / FN / TN)", fontweight="bold")
axes[0, 1].set_xlabel("Predicted Label")
axes[0, 1].set_ylabel("True Label")

# — Plot 3: Feature Distribution by Class
colors = ["#1a3a6b", "#e84a27", "#2e8b57"]
for idx, (species, color) in enumerate(zip(iris.target_names, colors)):
    mask = y == idx
    axes[1, 0].scatter(
        X[mask, 2], X[mask, 3],
        label=species, color=color, alpha=0.7, edgecolors="white", s=60
    )
axes[1, 0].set_title("Feature Space: Petal Length vs Petal Width", fontweight="bold")
axes[1, 0].set_xlabel("Petal Length (cm)")
axes[1, 0].set_ylabel("Petal Width (cm)")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# — Plot 4: KNN Decision Boundary (2D using petal features)
x_min, x_max = X_scaled[:, 2].min() - 1, X_scaled[:, 2].max() + 1
y_min, y_max = X_scaled[:, 3].min() - 1, X_scaled[:, 3].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

# Train a 2-feature KNN just for boundary visualization
knn_2d = KNeighborsClassifier(n_neighbors=optimal_k)
knn_2d.fit(X_train[:, 2:4], y_train)
Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

axes[1, 1].contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
for idx, (species, color) in enumerate(zip(iris.target_names, colors)):
    mask = y_test == idx
    axes[1, 1].scatter(
        X_test[mask, 2], X_test[mask, 3],
        label=species, color=color, edgecolors="black", s=60
    )
axes[1, 1].set_title(f"KNN Decision Boundary (K={optimal_k}, 2D)", fontweight="bold")
axes[1, 1].set_xlabel("Petal Length (scaled)")
axes[1, 1].set_ylabel("Petal Width (scaled)")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("iris_knn_results.png", dpi=150, bbox_inches="tight")

print("\n✅ All visualizations saved.")
print(f"\n{'='*55}")
print(f"  FINAL SUMMARY")
print(f"{'='*55}")
print(f"  Dataset     : Iris (150 samples, 4 features, 3 classes)")
print(f"  Algorithm   : K-Nearest Neighbors (KNN)")
print(f"  Optimal K   : {optimal_k}")
print(f"  Train/Test  : 80% / 20%  ({len(X_train)}/{len(X_test)} samples)")
print(f"  Scaling     : StandardScaler (mean=0, var=1)")
print(f"  Accuracy    : {acc * 100:.2f}%")
print(f"  F1 Score    : {f1:.4f}")
print(f"{'='*55}")
