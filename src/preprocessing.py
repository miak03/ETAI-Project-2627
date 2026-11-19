"""Simple data splitting and preprocessing helpers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_data(df: pd.DataFrame, data_config: dict, drop_blank_rows: bool = True) -> pd.DataFrame:
    """Apply the data fixes found during EDA, configured in `config.yaml`.

    Row-*preserving* repairs (recompute corrupted ratios, null out-of-range values, null
    impossible negatives) run on every row, so they apply identically to training and batch
    data. Row-*dropping* steps (exact duplicates, all-null rows) only run when
    `drop_blank_rows=True`, i.e. on training data — every batch row must keep its prediction.
    """
    df = df.copy()

    # Drop exact duplicate rows (every column except the ID, targets included).
    if drop_blank_rows and data_config.get("drop_duplicates", False):
        id_columns = [data_config["id_column"]] if data_config.get("id_column") else []
        df = df.drop_duplicates(subset=[c for c in df.columns if c not in id_columns])

    # Drop rows where every feature (non-target, non-dropped) is null.
    if drop_blank_rows:
        target = data_config["target"]
        drop_columns = data_config.get("drop_columns", [])
        features = [c for c in df.columns if c not in {target, *drop_columns}]
        df = df.dropna(subset=features, how="all")

    # Recompute corrupted columns from the row itself (e.g. mean = total / count). Done before the
    # negative check so sign-flipped values are repaired instead of lost.
    for fix in data_config.get("recompute_columns", []):
        expected = df[fix["numerator"]] / df[fix["denominator"]].where(df[fix["denominator"]] > 0)
        wrong = (df[fix["column"]] - expected).abs() > fix.get("tolerance", 0.01)
        df.loc[wrong, fix["column"]] = expected[wrong]

    # Values that break a row-wise rule (range, or vs. other columns of the same row) -> NaN.
    for rule in data_config.get("row_constraints", []):
        col, tol = rule["column"], rule.get("tolerance", 0.01)
        invalid = pd.Series(False, index=df.index)
        if "min_value" in rule:
            invalid |= df[col] < rule["min_value"]
        if "max_value" in rule:
            invalid |= df[col] >= rule["max_value"]
        if "at_least" in rule:
            invalid |= df[col] < df[rule["at_least"]] - tol
        if "at_most" in rule:
            invalid |= df[col] > df[rule["at_most"]].sum(axis=1, skipna=False) + tol
        df.loc[invalid, col] = np.nan

    # Impossible negative values are encoding errors, not real quantities -> NaN.
    for col in data_config.get("non_negative_columns", []):
        df.loc[df[col] < 0, col] = np.nan

    return df


def split_features_target(df: pd.DataFrame, data_config: dict):
    """Separate the target from the features, dropping the configured non-feature columns.

    Returns (X, y): `y` is the `target` column; `X` keeps every column except the target and
    `drop_columns` (IDs, the other target, the decoy noise column, the raw date...).
    """
    target = data_config["target"]
    drop_columns = data_config.get("drop_columns", [])

    y = df[target]
    X = df.drop(columns=[target, *drop_columns], errors="ignore")
    return X, y


def split_train_test(X, y, test_size: float, random_state: int = None, temporal: bool = False):
    """Split into train/test; temporal keeps the latest rows as the test set (no shuffle)."""
    if temporal:
        split = int(len(X) * (1 - test_size))
        return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
