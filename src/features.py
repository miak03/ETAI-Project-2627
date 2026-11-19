"""Config-driven, row-wise feature engineering (leak-safe: no fitting, no target use)."""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame, feature_config: list) -> pd.DataFrame:
    """Add the engineered features described in `feature_config`.

    Every feature is computed row-by-row from the current row alone (`ratio`, `product`,
    `indicator`, `missing`), so it is leak-safe: nothing is fitted and the target is never
    read, which means the exact same transform runs on the batch (test) rows.
    """
    df = df.copy()
    for spec in feature_config:
        kind, name = spec["type"], spec["name"]
        if kind == "ratio":
            num = df[spec["numerator"]].sum(axis=1, min_count=1)
            den = df[spec["denominator"]].sum(axis=1, min_count=1)
            df[name] = np.where(den != 0, num / den, np.nan)
        elif kind == "product":
            df[name] = df[spec["columns"]].prod(axis=1, min_count=1)
        elif kind == "indicator":
            df[name] = (df[spec["column"]] == spec.get("value", 0)).astype(int)
        elif kind == "missing":
            df[name] = df[spec["column"]].isna().astype(int)
    return df


def add_date_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Add day-of-week and month from `date_column`, called before the raw date is dropped.

    These are cheap calendar features a purchase-time model is allowed to use (they don't look
    into the future).
    """
    if not date_column or date_column not in df.columns:
        return df
    df = df.copy()
    dates = pd.to_datetime(df[date_column])
    df["purchase_dayofweek"] = dates.dt.dayofweek
    df["purchase_month"] = dates.dt.month
    return df
