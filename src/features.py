"""Config-driven, row-wise feature engineering (leak-safe: no fitting, no target use)."""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame, feature_config: list) -> pd.DataFrame:
    """Add engineered features defined in the config and return a new DataFrame."""
    df = df.copy()
    for spec in feature_config:
        kind, name = spec["type"], spec["name"]
        if kind == "ratio":
            num = df[spec["numerator"]].sum(axis=1, min_count=1)
            den = df[spec["denominator"]].sum(axis=1, min_count=1)
            df[name] = np.where(den != 0, num / den, np.nan)
        elif kind == "indicator":
            df[name] = (df[spec["column"]] == spec.get("value", 0)).astype(int)
        elif kind == "missing":
            df[name] = df[spec["column"]].isna().astype(int)
    return df
