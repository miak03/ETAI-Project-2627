"""Data loading."""
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)


def join_table(df: pd.DataFrame, path: str, join_key: str, features: list) -> pd.DataFrame:
    """Left-join a table of extra features (e.g. customer-level) on join_key."""
    if not path:
        return df
    table = load_data(path)
    return df.merge(table[[join_key, *features]], on=join_key, how="left")


def split_numeric_categorical(df: pd.DataFrame, features: list):
    """Split columns by dtype into (numeric, categorical)."""
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    return numeric, categorical
