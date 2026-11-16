"""Simple data splitting and preprocessing helpers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_data(df: pd.DataFrame, data_config: dict, drop_blank_rows: bool = True,
               stats: dict | None = None) -> pd.DataFrame:
    """Fix the data errors found during EDA (rationale in notebooks/miguel_eda.ipynb).

    drop_blank_rows=True means training data: row-dropping steps (duplicates, blank rows) only
    apply there, so no Kaggle test row is ever removed.

    Pass an empty dict as `stats` to get what every rule changed, counted on the data as it is when the
    rule runs (i.e. before that rule fixes it): rows_in, duplicate_rows, blank_rows, recomputed_values,
    filled_values, invalid_values (per rule column) and negative_values (per column).
    """
    df = df.copy()
    stats = stats if stats is not None else {}
    stats.update(rows_in=len(df), duplicate_rows=0, blank_rows=0, recomputed_values={}, filled_values={},
                 invalid_values={}, negative_values={})

    # Drop exact duplicate rows (every column except the ID, targets included).
    if drop_blank_rows and data_config.get("drop_duplicates", False):
        id_columns = [data_config["id_column"]] if data_config.get("id_column") else []
        before = len(df)
        df = df.drop_duplicates(subset=[c for c in df.columns if c not in id_columns])
        stats["duplicate_rows"] = before - len(df)

    # Drop exact duplicate rows (every column except the ID, targets included).
    if drop_blank_rows and data_config.get("drop_duplicates", False):
        id_columns = [data_config["id_column"]] if data_config.get("id_column") else []
        df = df.drop_duplicates(subset=[c for c in df.columns if c not in id_columns])

    # Drop rows where every feature (non-target, non-dropped) is null.
    if drop_blank_rows:
        target = data_config["target"]
        drop_columns = data_config.get("drop_columns", [])
        features = [c for c in df.columns if c not in {target, *drop_columns}]
        before = len(df)
        df = df.dropna(subset=features, how="all")
        stats["blank_rows"] = before - len(df)

    # Recompute corrupted columns from the row itself (e.g. mean = total / count). Done before the
    # negative check so sign-flipped values are repaired instead of lost.
    for fix in data_config.get("recompute_columns", []):
        expected = df[fix["numerator"]] / df[fix["denominator"]].where(df[fix["denominator"]] > 0)
        wrong = (df[fix["column"]] - expected).abs() > fix.get("tolerance", 0.01)
        stats["recomputed_values"][fix["column"]] = int((wrong & df[fix["column"]].notna()).sum())
        if fix.get("fill_missing", False):  # also fill a missing value when numerator and count are known
            filled = df[fix["column"]].isna() & expected.notna()
            stats["filled_values"][fix["column"]] = int(filled.sum())
            wrong |= filled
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
        stats["invalid_values"][col] = int((invalid & df[col].notna()).sum())
        df.loc[invalid, col] = np.nan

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
        stats["negative_values"][col] = int((df[col] < 0).sum())
        df.loc[df[col] < 0, col] = np.nan

    return df


def split_features_target(df: pd.DataFrame, data_config: dict):
    """Separate the target column from the input features."""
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
