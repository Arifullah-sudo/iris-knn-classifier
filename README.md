# Project 2: Data Classification Using AI
**DecodeLabs Industrial Training Kit — Batch 2026**

A supervised machine learning project that classifies Iris flower species using the K-Nearest Neighbors (KNN) algorithm.

---

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 100% |
| F1 Score | 1.0000 |
| Optimal K | 2 |
| Train/Test Split | 80% / 20% |

---

## Project Structure
```
project2/
│
├── iris_knn_classifier.py   # Main script
├── iris_knn_results.png     # Output visualizations
└── README.md
```

---

## Pipeline
```
Iris Dataset → Feature Scaling → Train/Test Split → KNN → Confusion Matrix + F1 Score
```

1. **Load Dataset** — Iris (150 samples, 4 features, 3 classes)
2. **Feature Scaling** — StandardScaler (mean=0, variance=1)
3. **Train/Test Split** — 80% training, 20% testing, shuffled
4. **Optimal K** — Elbow method (tested K=1 to 20)
5. **Train KNN** — fit() → predict()
6. **Evaluate** — Confusion Matrix + F1 Score
7. **Visualize** — 4 plots saved as PNG

---

## Dataset
- **Name:** Iris Dataset (built into scikit-learn)
- **Samples:** 150 (balanced — 50 per class)
- **Features:** Sepal Length, Sepal Width, Petal Length, Petal Width
- **Classes:** Setosa, Versicolor, Virginica

---

## Requirements
```
Python 3.8+
scikit-learn
pandas
numpy
matplotlib
seaborn
```

---

## Installation & Run

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# Run the project
python iris_knn_classifier.py
```

---

## Output
- Prints dataset overview, training/testing split, optimal K, and full classification report in terminal
- Saves `iris_knn_results.png` with 4 plots:
  - Elbow Curve (Optimal K selection)
  - Confusion Matrix
  - Feature Space (Petal Length vs Petal Width)
  - KNN Decision Boundary (2D)

---

## Key Concepts Covered
- Supervised Learning
- Feature Scaling (StandardScaler)
- Train/Test Split
- K-Nearest Neighbors (KNN)
- Confusion Matrix (TP, FP, FN, TN)
- F1 Score (Precision & Recall tradeoff)
- Elbow Method for hyperparameter tuning

---

**Powered by DecodeLabs** | decodelabs.tech@gmail.com
