"""Simple data splitting and preprocessing helpers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_data(df: pd.DataFrame, data_config: dict, drop_blank_rows: bool = True) -> pd.DataFrame:
    """Fix the data errors found during EDA (rationale in eda.ipynb)."""
    df = df.copy()

    # Drop rows where every feature (non-target, non-dropped) is null.
    if drop_blank_rows:
        target = data_config["target"]
        drop_columns = data_config.get("drop_columns", [])
        features = [c for c in df.columns if c not in {target, *drop_columns}]
        df = df.dropna(subset=features, how="all")

    # Impossible negative values are encoding errors, not real quantities -> NaN.
    for col in data_config.get("non_negative_columns", []):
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
