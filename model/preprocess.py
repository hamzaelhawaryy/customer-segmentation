import pandas as pd

# The 3 columns used to build the segments (same order as in the notebook)
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def check_columns(df):
    """Make sure the data has the 3 columns we need and no missing values."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[FEATURES].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.isnull().any().any():
        raise ValueError("Data has missing or non-numeric values in the 3 columns.")
    return df


def scale(df, scaler):
    """Check the columns, then scale them with the saved StandardScaler."""
    df = check_columns(df)
    return scaler.transform(df)
