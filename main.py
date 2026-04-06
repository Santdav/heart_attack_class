import sys
import os

# Allow imports from src/ when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.preprocess import get_data, FEATURE_COLS
from src.train import train_decision_tree, train_random_forest
from src.evaluate import evaluate_all
from src.utils import save_model, print_summary, set_plot_style, plot_decision_tree, plot_depth_vs_accuracy


# ── Config ────────────────────────────────────────────────────────────────────

SAVE_MODELS = True


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main():
    set_plot_style()

    # ── 1. Load & preprocess ──────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  STEP 1 - Preprocessing")
    print("=" * 50)

    X_train, X_test, y_train, y_test = get_data()

    print(f"   Train size : {X_train.shape[0]} rows")
    print(f"   Test size  : {X_test.shape[0]} rows")

    # ── 2. Train ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  STEP 2 - Training")
    print("=" * 50)

    dt_grid = train_decision_tree(X_train, y_train)
    rf_grid = train_random_forest(X_train, y_train)

    dt = dt_grid.best_estimator_
    rf = rf_grid.best_estimator_

    # ── 3. Save models ────────────────────────────────────────────────────────
    if SAVE_MODELS:
        print("\n" + "=" * 50)
        print("  STEP 3 - Saving Models")
        print("=" * 50)
        save_model(dt, "decision_tree.pkl")
        save_model(rf, "random_forest.pkl")

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  STEP 4 - Evaluation")
    print("=" * 50)

    models = {
        "Decision Tree": dt,
        "Random Forest": rf,
    }

    evaluate_all(models, X_train, X_test, y_train, y_test)

    # ── 5. Extra visualizations ───────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  STEP 5 - Extra Visualizations")
    print("=" * 50)

    print("\n Plotting Decision Tree structure...")
    plot_decision_tree(dt, feature_names=FEATURE_COLS, max_depth=3)

    print("\n Plotting depth vs. accuracy curve...")
    plot_depth_vs_accuracy(X_train, y_train, X_test, y_test)

    # ── 6. Final summary ──────────────────────────────────────────────────────
    print_summary(models, X_test, y_test)

    print(" Pipeline complete. All outputs saved to outputs/\n")


if __name__ == "__main__":
    from src.train import load_model

    dt = load_model("decision_tree.pkl")
    rf = load_model("random_forest.pkl")

    print("DT params:", dt.get_params())
    print("RF params:", rf.get_params())
    print("--------------")
    main()