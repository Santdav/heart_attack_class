import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree


# ── Constants ─────────────────────────────────────────────────────────────────

FIGURES_DIR = "outputs/figures"
MODELS_DIR  = "outputs/models"


# ── Directory helpers ─────────────────────────────────────────────────────────

def ensure_dirs() -> None:
    """Create all output directories if they don't exist."""
    for path in [FIGURES_DIR, MODELS_DIR]:
        os.makedirs(path, exist_ok=True)


# ── Model persistence ─────────────────────────────────────────────────────────

def save_model(model, filename: str) -> None:
    """Serialize a trained model to outputs/models/."""
    ensure_dirs()
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)

    print(f"    Saved -> {path}")

def load_model(filename: str):
    """Load a serialized model from outputs/models/."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: '{path}'. "
            "Run train.py first to generate the model files."
        )
    return joblib.load(path)


# ── Figure helpers ────────────────────────────────────────────────────────────

def save_figure(fig: plt.Figure, filename: str, dpi: int = 150) -> None:
    """Save a matplotlib figure to outputs/figures/."""
    ensure_dirs()
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    print(f"     Saved -> {path}")


def set_plot_style() -> None:
    """
    Apply a consistent matplotlib style across all plots.
    Call once at the top of any script or notebook that generates figures.
    """
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.edgecolor":    "#cccccc",
        "axes.grid":         True,
        "grid.color":        "#eeeeee",
        "grid.linestyle":    "-",
        "grid.linewidth":    0.8,
        "font.family":       "sans-serif",
        "font.size":         11,
        "axes.titlesize":    14,
        "axes.titleweight":  "bold",
        "axes.labelsize":    12,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "legend.framealpha": 0.9,
        "figure.dpi":        100,
    })


# ── Decision Tree visualization ───────────────────────────────────────────────

def plot_decision_tree(
    model,
    feature_names: list,
    class_names: list = ["Negative", "Positive"],
    max_depth: int = 3,
    save: bool = True,
    filename: str = "decision_tree_visualization.png",
) -> None:
    """
    Visualize the trained Decision Tree up to a given depth.

    Args:
        model      : fitted DecisionTreeClassifier
        max_depth  : how many levels to render (full tree can be unreadable)
        save       : whether to save the figure
        filename   : output filename inside outputs/figures/
    """
    ensure_dirs()

    fig, ax = plt.subplots(figsize=(20, 8))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        max_depth=max_depth,
        ax=ax,
        fontsize=10,
        impurity=True,
        proportion=False,
    )

    ax.set_title(
        f"Decision Tree (showing depth =< {max_depth})",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )

    plt.tight_layout()

    if save:
        save_figure(fig, filename)

    plt.show()


# ── Depth vs. accuracy curve ──────────────────────────────────────────────────

def plot_depth_vs_accuracy(
    X_train, y_train,
    X_test,  y_test,
    max_depth_range: range = range(1, 16),
    save: bool = True,
) -> None:
    """
    Train a Decision Tree at each depth and plot train vs. test accuracy.
    Useful for visualizing the bias-variance tradeoff and choosing max_depth.
    """
    from sklearn.tree import DecisionTreeClassifier

    train_scores, test_scores = [], []

    for depth in max_depth_range:
        dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
        dt.fit(X_train, y_train)
        train_scores.append(dt.score(X_train, y_train))
        test_scores.append(dt.score(X_test, y_test))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(max_depth_range, train_scores, label="Train accuracy", color="#2563eb", linewidth=2, marker="o")
    ax.plot(max_depth_range, test_scores,  label="Test accuracy",  color="#16a34a", linewidth=2, marker="s")

    ax.set_xlabel("Max Depth")
    ax.set_ylabel("Accuracy")
    ax.set_title("Decision Tree - Depth vs. Accuracy")
    ax.legend()
    ax.set_xticks(list(max_depth_range))

    plt.tight_layout()

    if save:
        save_figure(fig, "depth_vs_accuracy.png")

    plt.show()


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(models: dict, X_test, y_test) -> None:
    """
    Print a concise accuracy summary for all models.

    Args:
        models: dict of {"Model Name": fitted_model}
    """
    print("\n" + "=" * 40)
    print("  MODEL SUMMARY")
    print("=" * 40)
    for name, model in models.items():
        acc = model.score(X_test, y_test)
        print(f"  {name:<20} Accuracy: {acc:.4f}")
    print("=" * 40 + "\n")