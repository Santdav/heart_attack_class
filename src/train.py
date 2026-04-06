import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from src.preprocess import get_data


# ── Constants ─────────────────────────────────────────────────────────────────

MODELS_DIR = "outputs/models"
RANDOM_STATE = 42
CV_FOLDS = 5


# ── Hyperparameter grids ──────────────────────────────────────────────────────

DT_PARAM_GRID = {
    "max_depth":        [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "criterion":        ["gini", "entropy"],
}

RF_PARAM_GRID = {
    "n_estimators":     [50, 100, 200],
    "max_depth":        [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "max_features":     ["sqrt", "log2"],
}


# ── Training functions ────────────────────────────────────────────────────────

def train_decision_tree(X_train, y_train) -> GridSearchCV:
    """
    Train a Decision Tree with GridSearchCV.
    Scoring on recall for the positive class (heart disease present)
    since false negatives carry higher clinical cost.

    Returns the fitted GridSearchCV object (best estimator accessible
    via .best_estimator_).
    """
    print(" Training Decision Tree...")

    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=dt,
        param_grid=DT_PARAM_GRID,
        scoring="recall",
        cv=CV_FOLDS,
        n_jobs=-1,
        verbose=1,
    )

    grid_search.fit(X_train, y_train)

    print(f"   Best params : {grid_search.best_params_}")
    print(f"   Best recall (CV) : {grid_search.best_score_:.4f}")

    return grid_search


def train_random_forest(X_train, y_train) -> GridSearchCV:
    """
    Train a Random Forest with GridSearchCV.
    Same recall-focused scoring as the Decision Tree for fair comparison.

    Returns the fitted GridSearchCV object.
    """
    print("\n Training Random Forest...")

    rf = RandomForestClassifier(
        random_state=RANDOM_STATE,
        oob_score=True,    # enables out-of-bag error estimate
    )

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=RF_PARAM_GRID,
        scoring="recall",
        cv=CV_FOLDS,
        n_jobs=-1,
        verbose=1,
    )

    grid_search.fit(X_train, y_train)

    best_rf = grid_search.best_estimator_
    print(f"   Best params      : {grid_search.best_params_}")
    print(f"   Best recall (CV) : {grid_search.best_score_:.4f}")
    print(f"   OOB score        : {best_rf.oob_score_:.4f}")

    return grid_search


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model, filename: str) -> None:
    """Serialize a trained model to outputs/models/."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)

    print(f"    Saved -> {path}")

def load_model(filename: str):
    """Load a serialized model from outputs/models/."""
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()

    # Train both models
    dt_grid = train_decision_tree(X_train, y_train)
    rf_grid = train_random_forest(X_train, y_train)

    # Save best estimators
    print("\n Saving models...")
    save_model(dt_grid.best_estimator_, "decision_tree.pkl")
    save_model(rf_grid.best_estimator_, "random_forest.pkl")

    print("\n Training complete. Models saved to outputs/models/")