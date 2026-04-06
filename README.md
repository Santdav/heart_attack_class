# 🫀 Heart Disease Classification — Decision Tree vs. Random Forest

A supervised machine learning project that trains and compares a **Decision Tree** and a **Random Forest** classifier to predict the presence or absence of heart disease from clinical patient data. The project emphasizes model interpretability, comparative analysis, and clinical feature importance.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Notebooks](#notebooks)
- [Methods](#methods)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Technologies](#technologies)

---

## Overview

Heart disease is one of the leading causes of death worldwide. Early and accurate classification of patients at risk can assist clinical decision-making and enable timely intervention. This project builds two tree-based classifiers — a single Decision Tree and an ensemble Random Forest — and compares their performance in terms of accuracy, precision, recall, F1-score, and ROC-AUC.

A core focus of this project is **model interpretability**: the Decision Tree is fully visualized to expose the decision rules learned from the data, while Random Forest feature importances reveal which clinical signals drive predictions.

**Target variable:**
- `0` — Negative (no heart disease)
- `1` — Positive (heart disease)

---

## Dataset

**Source:** [Heart Disease Classification Dataset — Kaggle (bharath011)](https://www.kaggle.com/datasets/bharath011/heart-disease-classification-dataset)

The dataset contains clinical measurements collected from patients. Each row represents one patient record.

| Feature | Description |
|---|---|
| `age` | Patient age in years |
| `gender` | Patient gender |
| `impluse` | Pulse rate (impulse) in bpm |
| `pressurehight` | Systolic blood pressure (mmHg) |
| `pressurelow` | Diastolic blood pressure (mmHg) |
| `glucose` | Blood glucose level (mg/dL) |
| `kcm` | Creatine kinase-MB (CK-MB) enzyme level — cardiac marker |
| `troponin` | Troponin level — protein released during cardiac injury |
| `class` | **Target** — `negative` / `positive` (encoded as 0 / 1) |

> **Note on clinical context:** `troponin` and `kcm` (CK-MB) are biomarkers released into the bloodstream when heart muscle is damaged. Elevated levels are strongly associated with acute myocardial infarction (heart attack).

---

## Project Structure

```
heart-disease-classification/
│
├── data/
│   └── heart_disease.csv          # Raw dataset (download from Kaggle)
│
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory Data Analysis
│   └── 02_experiments.ipynb       # Interactive model experiments & visualizations
│
├── src/
│   ├── preprocess.py              # Data loading, cleaning, encoding, splitting
│   ├── train.py                   # Model training + hyperparameter tuning
│   ├── evaluate.py                # Metrics, confusion matrix, ROC curve
│   └── utils.py                   # Shared helpers (plotting, saving models, etc.)
│
├── outputs/
│   ├── figures/                   # All saved plots (PNG)
│   └── models/                    # Serialized trained models (.pkl)
│
├── main.py                        # Entry point — runs full pipeline end-to-end
├── requirements.txt
└── README.md
```

---

## Notebooks

### `01_eda.ipynb` — Exploratory Data Analysis

- Dataset overview: shape, dtypes, missing values, duplicates
- Target class distribution (balance check)
- Univariate distributions for all numerical features (histograms + KDE)
- Bivariate analysis: feature distributions split by class (positive vs. negative)
- Correlation heatmap
- Outlier detection via IQR / box plots
- Clinical observations: troponin and CK-MB as candidate discriminators

### `02_experiments.ipynb` — Interactive Experiments

- Sandbox for trying different hyperparameters and visualizing results interactively
- Decision Tree visualization (`plot_tree`) at varying depths
- Feature importance plots
- ROC curve overlays for both models
- Confusion matrix comparisons

---

## Scripts

### `src/preprocess.py`
Loads the raw CSV, encodes the target column (`negative → 0`, `positive → 1`), handles any type casting, and returns a stratified train/test split ready for modeling.

### `src/train.py`
Trains both the Decision Tree and Random Forest classifiers. Runs `GridSearchCV` for hyperparameter tuning on each model and serializes the best estimators to `outputs/models/`.

### `src/evaluate.py`
Accepts a trained model and test set, then computes and saves: classification report, confusion matrix, ROC curve, and cross-validation scores.

### `src/utils.py`
Shared utilities: figure saving, model persistence (`joblib`), and reusable plot formatting.

### `main.py`
Orchestrates the full pipeline end-to-end:
```bash
python main.py
```
Runs preprocessing → training → evaluation for both models and writes all outputs.

---

## Methods

### Preprocessing

- Target column encoded: `negative → 0`, `positive → 1`
- No imputation required (dataset is complete)
- Stratified train/test split to preserve class proportions

### Decision Tree

A single CART (Classification and Regression Tree) trained by recursively splitting the feature space to minimize Gini impurity. Depth is controlled to balance bias and variance. The resulting tree is fully visualizable and interpretable at every node.

### Random Forest

An ensemble of decision trees trained on bootstrapped samples of the training data, with random feature subsampling at each split (`max_features`). Predictions are made by majority vote across all trees. Reduces the variance of a single tree at the cost of interpretability, compensated by feature importance scores.

### Hyperparameter Tuning

Both models are tuned via `GridSearchCV` with 5-fold cross-validation:

| Parameter | Decision Tree | Random Forest |
|---|---|---|
| `max_depth` | [3, 5, 7, 10, None] | [5, 10, 20, None] |
| `min_samples_split` | [2, 5, 10] | [2, 5, 10] |
| `n_estimators` | — | [50, 100, 200] |
| `max_features` | — | ['sqrt', 'log2'] |

### Evaluation Metrics

Given the binary medical classification context, **recall for the positive class** (sensitivity) is prioritized — a false negative (missing a patient with heart disease) carries higher clinical cost than a false positive.

- Accuracy
- Precision, Recall, F1-score (per class)
- ROC-AUC
- Confusion Matrix
- 5-fold Cross-Validation Mean Accuracy

---

## Results

### Best Hyperparameters (via GridSearchCV, scoring = recall)

| Parameter | Decision Tree | Random Forest |
|---|---|---|
| `criterion` | `gini` | `gini` |
| `max_depth` | `5` | `10` |
| `min_samples_split` | `10` | `2` |
| `min_samples_leaf` | `1` | `1` |
| `max_features` | — | `log2` |
| `n_estimators` | — | `50` |

### Performance on Test Set (80/20 stratified split)

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Accuracy | 98% | 98% |
| Precision (positive) | 0.98 | 0.99 |
| Recall (positive) | 0.99 | 0.99 |
| F1-score (positive) | 0.98 | 0.99 |
| ROC-AUC | 0.981 | 0.992 |
| CV Recall (5-fold) | 0.9938 ± 0.0031 | 0.9831 ± 0.0123 |

### Confusion Matrices

| | Decision Tree | Random Forest |
|---|---|---|
| True Negatives | 99 | 100 |
| False Positives | 3 | 2 |
| False Negatives | 2 | 2 |
| True Positives | 160 | 160 |

---

## Installation

**Requirements:** Python 3.10+

```bash
# Clone the repository
git clone https://github.com/Santdav/heart-disease-classification.git
cd heart-disease-classification

# Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
jupyter
```

### Dataset Setup

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/bharath011/heart-disease-classification-dataset)
2. Place `Heart Attack.csv` inside the `data/` folder

---

## Usage

### Run the full pipeline

```bash
python main.py
```

This runs preprocessing → training → evaluation for both models and saves all outputs to `outputs/`.

### Explore interactively

```bash
jupyter notebook
```

1. Open `notebooks/01_eda.ipynb` to explore the data
2. Open `notebooks/02_experiments.ipynb` to experiment with models interactively

---

## Key Findings

- **`troponin` is the dominant predictor** — accounting for ~61–62% of feature importance in both models. This aligns with its established clinical role as the gold-standard biomarker for acute myocardial infarction. `kcm` (CK-MB) is a distant but meaningful second at ~29–36%.

- **The remaining 6 features (age, gender, blood pressure, glucose, pulse) contribute almost nothing** — combined importance under 5% in the Decision Tree and ~8% in Random Forest. This suggests the dataset's classification signal is almost entirely carried by the two cardiac biomarkers.

- **Both models achieve 98% accuracy** with nearly identical confusion matrices — only 4–5 misclassifications each out of 264 test samples. The Random Forest edges ahead slightly (AUC 0.992 vs 0.981).

- **The Decision Tree outperforms Random Forest on CV recall** (0.9938 ± 0.0031 vs 0.9831 ± 0.0123) and is also more consistent across folds (lower standard deviation). This is a notable result — the simpler model generalizes better on the metric that matters most clinically.

- **Scores this high warrant a note of caution**: `troponin` and CK-MB are definitive diagnostic markers in real clinical settings, so near-perfect classification is clinically plausible — but this dataset should not be treated as a substitute for a validated diagnostic pipeline.

---

## Technologies

| Tool | Purpose |
|---|---|
| `scikit-learn` | Model training, evaluation, tuning |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualization |
| `Jupyter Notebook` | Interactive development |

---

## Author

**Santiago** · Systems Engineering Student @ Universidad Metropolitana, Caracas  
GitHub: [@Santdav](https://github.com/Santdav)