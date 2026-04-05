import pandas as pd
from sklearn.model_selection import train_test_split


# ── Constants ────────────────────────────────────────────────────────────────

DATA_PATH = "data/Heart Attack.csv"

FEATURE_COLS = [
    "age",
    "gender",
    "impluse",
    "pressurehight",
    "pressurelow",
    "glucose",
    "kcm",
    "troponin",
]

TARGET_COL = "class"


# ── Main function ─────────────────────────────────────────────────────────────

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
      - Strip whitespace from column names
      - Drop duplicate rows
      - Drop rows with missing values
    """
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    df = df.dropna()
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode the target column:
      'negative' -> 0
      'positive'  -> 1
    """
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].str.strip().map({"negative": 0, "positive": 1})

    # Catch any unexpected values
    if df[TARGET_COL].isna().any():
        raise ValueError(
            "Target encoding failed — unexpected values found in 'class' column. "
            f"Unique values: {df[TARGET_COL].unique()}"
        )

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Split into train/test sets.
    Stratified on the target to preserve class proportions.

    Returns: X_train, X_test, y_train, y_test
    """
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def get_data(path: str = DATA_PATH) -> tuple:
    """
    Full pipeline shortcut:
      load -> clean -> encode -> split

    Returns: X_train, X_test, y_train, y_test
    """
    df = load_data(path)
    df = clean_data(df)
    df = encode_target(df)
    X_train, X_test, y_train, y_test = split_data(df)
    return X_train, X_test, y_train, y_test


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()

    print(" Preprocessing complete")
    print(f"   Train size : {X_train.shape[0]} rows")
    print(f"   Test size  : {X_test.shape[0]} rows")
    print(f"   Features   : {list(X_train.columns)}")
    print(f"\n   Class distribution (train):")
    print(y_train.value_counts().rename({0: "negative", 1: "positive"}))