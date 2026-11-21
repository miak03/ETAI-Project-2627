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
        elif kind == "product":
            df[name] = df[spec["columns"]].prod(axis=1, min_count=1)
        elif kind == "indicator":
            df[name] = (df[spec["column"]] == spec.get("value", 0)).astype(int)
        elif kind == "missing":
            df[name] = df[spec["column"]].isna().astype(int)
    return df


CYCLES = {"purchase_dayofweek": 7, "purchase_month": 12}    # period of each calendar feature


def add_date_features(df: pd.DataFrame, date_column: str, cyclical: bool = False) -> pd.DataFrame:
    """Add day-of-week and month from the date column (called before it is dropped).

    cyclical=True replaces each number by a sin / cos pair on a circle of its period (December is next to
    January, Sunday next to Monday): purchase_month_sin, purchase_month_cos, purchase_dayofweek_sin, ...
    """
    if not date_column or date_column not in df.columns:
        return df
    df = df.copy()
    dates = pd.to_datetime(df[date_column])
    df["purchase_dayofweek"] = dates.dt.day_of_week
    df["purchase_month"] = dates.dt.month
    if cyclical:
        for name, period in CYCLES.items():
            angle = 2 * np.pi * (df[name] - (1 if name == "purchase_month" else 0)) / period
            df[f"{name}_sin"], df[f"{name}_cos"] = np.sin(angle), np.cos(angle)
            df = df.drop(columns=name)
    return df
