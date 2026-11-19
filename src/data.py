"""Data loading."""
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)


def join_table(df: pd.DataFrame, path: str, join_key: str, features: list) -> pd.DataFrame:
    """Left-join an optional extra table (e.g. customer-level) on `join_key`.

    Only the columns in `features` are brought in, so IDs or other irrelevant columns don't
    leak in. A missing/empty `path` returns `df` unchanged.
    """
    if not path:
        return df
    table = load_data(path)
    return df.merge(table[[join_key, *features]], on=join_key, how="left")


def split_numeric_categorical(df: pd.DataFrame, features: list):
    """Split `features` into (numeric, categorical) by pandas dtype.

    The preprocessor needs this to route each column to the right branch: impute + scale for
    numeric columns, impute + encode for categorical ones.
    """
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    return numeric, categorical
