import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import cross_val_score


# ── Constants ─────────────────────────────────────────────────────────────────

FIGURES_DIR = "outputs/figures"
CV_FOLDS    = 5
CLASS_NAMES = ["Negative", "Positive"]


# ── Individual metric functions ───────────────────────────────────────────────

def print_classification_report(model, X_test, y_test, model_name: str) -> None:
    """Print precision, recall, F1 and support for both classes."""
    y_pred = model.predict(X_test)
    print(f"\n{'-'*50}")
    print(f"  Classification Report — {model_name}")
    print(f"{'-'*50}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


def get_cv_scores(model, X_train, y_train, scoring: str = "recall") -> np.ndarray:
    """Return cross-validation scores for a fitted model."""
    scores = cross_val_score(
        model, X_train, y_train,
        cv=CV_FOLDS,
        scoring=scoring,
        n_jobs=-1,
    )
    return scores


def print_cv_summary(scores: np.ndarray, model_name: str, scoring: str = "recall") -> None:
    """Print mean ± std of cross-validation scores."""
    print(f"  {model_name} | CV {scoring} : {scores.mean():.4f} +- {scores.std():.4f}")


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_confusion_matrices(
    models: dict,
    X_test,
    y_test,
    save: bool = True,
) -> None:
    """
    Side-by-side confusion matrices for all models passed in.

    Args:
        models: dict of {"Model Name": fitted_model}
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5))
    if len(models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=13, fontweight="bold", pad=12)

    fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "confusion_matrices.png")
        plt.savefig(path, bbox_inches="tight", dpi=150)

        print(f"    Saved -> {path}")
    plt.show()


def plot_roc_curves(
    models: dict,
    X_test,
    y_test,
    save: bool = True,
) -> None:
    """
    Overlaid ROC curves for all models passed in.

    Args:
        models: dict of {"Model Name": fitted_model}
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea"]

    for (name, model), color in zip(models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name}  (AUC = {auc:.3f})", color=color, linewidth=2)

    # Diagonal baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "roc_curves.png")
        plt.savefig(path, bbox_inches="tight", dpi=150)

        print(f"    Saved -> {path}")
    plt.show()


def plot_feature_importance(
    model,
    feature_names: list,
    model_name: str = "Random Forest",
    top_n: int = None,
    save: bool = True,
) -> None:
    """
    Horizontal bar chart of feature importances.
    Works with any sklearn model that exposes .feature_importances_.

    Args:
        top_n: if set, only plot the top N features
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    if top_n:
        indices = indices[:top_n]

    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(8, max(4, len(indices) * 0.5)))

    bars = ax.barh(
        sorted_features[::-1],
        sorted_importances[::-1],
        color="#2563eb",
        edgecolor="white",
    )

    # Value labels on bars
    for bar, val in zip(bars, sorted_importances[::-1]):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=10,
        )

    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Feature Importances — {model_name}", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, sorted_importances.max() + 0.08)

    plt.tight_layout()

    if save:
        filename = f"feature_importance_{model_name.lower().replace(' ', '_')}.png"
        path = os.path.join(FIGURES_DIR, filename)
        plt.savefig(path, bbox_inches="tight", dpi=150)

        print(f"    Saved -> {path}")
    plt.show()


def plot_cv_comparison(
    models: dict,
    X_train,
    y_train,
    scoring: str = "recall",
    save: bool = True,
) -> None:
    """
    Box plot comparing cross-validation score distributions across models.

    Args:
        models: dict of {"Model Name": fitted_model}
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_scores = {}
    for name, model in models.items():
        scores = get_cv_scores(model, X_train, y_train, scoring=scoring)
        all_scores[name] = scores
        print_cv_summary(scores, name, scoring)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.boxplot(
        all_scores.values(),
        labels=all_scores.keys(),
        patch_artist=True,
        boxprops=dict(facecolor="#dbeafe", color="#2563eb"),
        medianprops=dict(color="#dc2626", linewidth=2),
        whiskerprops=dict(color="#2563eb"),
        capprops=dict(color="#2563eb"),
    )

    ax.set_ylabel(f"CV {scoring.capitalize()} Score", fontsize=12)
    ax.set_title(f"Cross-Validation {scoring.capitalize()} Comparison", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "cv_comparison.png")
        plt.savefig(path, bbox_inches="tight", dpi=150)

        print(f"    Saved -> {path}")
    plt.show()


# ── Full evaluation runner ────────────────────────────────────────────────────

def evaluate_all(models: dict, X_train, X_test, y_train, y_test) -> None:
    """
    Run the full evaluation suite for all models:
      - Classification reports
      - Confusion matrices
      - ROC curves
      - Feature importances (for models that support it)
      - CV comparison

    Args:
        models: dict of {"Model Name": fitted_model}
    """
    from preprocess import FEATURE_COLS

    print("\n" + "=" * 50)
    print("  EVALUATION")
    print("=" * 50)

    # Classification reports
    for name, model in models.items():
        print_classification_report(model, X_test, y_test, name)

    # Plots
    print("\n Generating plots...")
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    plot_cv_comparison(models, X_train, y_train)

    # Feature importances for models that expose .feature_importances_
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(model, FEATURE_COLS, model_name=name)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from preprocess import get_data
    from train import load_model

    X_train, X_test, y_train, y_test = get_data()

    models = {
        "Decision Tree":  load_model("decision_tree.pkl"),
        "Random Forest":  load_model("random_forest.pkl"),
    }

    evaluate_all(models, X_train, X_test, y_train, y_test)