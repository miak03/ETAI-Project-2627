"""Cleaning (row-wise rules from the EDA) and the learned preprocessing that lives inside the pipeline.

`clean_data` fixes the data errors before any modelling (rationale in notebooks/miguel_eda.ipynb).
`build_preprocessor` is the part that is *learned* (medians, percentiles, category encodings), so it
sits inside the Pipeline and is re-fitted on the training part of every fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, TargetEncoder


# --------------------------------------------------------------------------------------------------
# Cleaning (fixed rules, no fitting)
# --------------------------------------------------------------------------------------------------

def clean_data(df: pd.DataFrame, data_config: dict, drop_blank_rows: bool = True,
               stats: dict | None = None) -> pd.DataFrame:
    """Fix the data errors found during EDA.

    drop_blank_rows=True means training data: the row-dropping steps (duplicates, blank rows) only
    apply there, so no row to be predicted is ever removed. Every other rule uses the row itself only.

    Pass an empty dict as `stats` to get what every rule changed, counted on the data as it is when the
    rule runs: rows_in, duplicate_rows, blank_rows, recomputed_values, filled_values, invalid_values
    (per rule column) and negative_values (per column).
    """
    df = df.copy()
    stats = stats if stats is not None else {}
    stats.update(rows_in=len(df), duplicate_rows=0, blank_rows=0, no_date_rows=0, recomputed_values={}, filled_values={},
                 invalid_values={}, negative_values={})
    date_column = data_config.get("date_column")
    # Informational: rows without a purchase date in the raw data (in train.csv these 65 are rows with every feature missing; they are dropped below
    # as duplicates / blank rows). `no_date_rows` counts the ones that reach the end of the row-dropping steps (a row with features but no date).
    stats["missing_date_raw"] = int(df[date_column].isna().sum()) if date_column in df.columns else 0

    # Exact duplicate rows (every column except the ID, targets included).
    if drop_blank_rows and data_config.get("drop_duplicates", False):
        id_columns = [data_config["id_column"]] if data_config.get("id_column") else []
        before = len(df)
        df = df.drop_duplicates(subset=[c for c in df.columns if c not in id_columns])
        stats["duplicate_rows"] = before - len(df)

    # Rows where every feature (non-target, non-dropped) is null.
    if drop_blank_rows:
        target = data_config["target"]
        features = [c for c in df.columns if c not in {target, *data_config.get("drop_columns", [])}]
        before = len(df)
        df = df.dropna(subset=features, how="all")
        stats["blank_rows"] = before - len(df)

        # A training row needs its purchase date (the date-gap folds and the hold-out are built on it). The date cannot be rebuilt exactly from the
        # row itself (no previous-purchase date in it), so such a row is dropped and counted. (None is left in train.csv: all 65 rows without a date
        # are blank rows and went in the steps above.)
        if date_column in df.columns:
            before = len(df)
            df = df[df[date_column].notna()]
            stats["no_date_rows"] = before - len(df)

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

    # Impossible negative values are encoding errors, not real quantities -> NaN.
    for col in data_config.get("non_negative_columns", []):
        stats["negative_values"][col] = int((df[col] < 0).sum())
        df.loc[df[col] < 0, col] = np.nan

    # Recover missing values that are fully determined by other columns of the same row (identities that
    # hold exactly on every row where both sides are known; checked in notebooks/data_cleaning.ipynb). Runs
    # last, so values the rules above set to missing can be recovered too. Only fills, never overwrites.
    stats["derived_values"] = {}
    for rule in data_config.get("derive_columns", []):
        col = rule["column"]
        target = df[col].isna()
        if rule.get("when"):
            target &= df.eval(rule["when"]).fillna(False).astype(bool)
        value = df.eval(rule["formula"])
        target &= value.notna()
        stats["derived_values"][col] = stats["derived_values"].get(col, 0) + int(target.sum())
        df.loc[target, col] = value[target]

    return df


# --------------------------------------------------------------------------------------------------
# Learned preprocessing (fitted inside the pipeline, per fold)
# --------------------------------------------------------------------------------------------------

class ClipOutliers(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Winsorize numeric columns to percentiles fitted on the training data."""

    def __init__(self, lower: float = 0.0, upper: float = 1.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_ = np.nanpercentile(X, self.lower * 100, axis=0)
        self.upper_ = np.nanpercentile(X, self.upper * 100, axis=0)
        self.n_features_in_ = np.shape(X)[1]
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


class RareLevelGrouper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Group categorical levels seen fewer than `min_count` times in the training data into "other".

    Levels never seen in training are also mapped to "other" (fitted on the training fold only).
    """

    def __init__(self, min_count: int = 1):
        self.min_count = min_count

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.keep_ = [set(frame[c].value_counts().loc[lambda v: v >= self.min_count].index) for c in frame]
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = np.empty(frame.shape, dtype=object)
        for i, c in enumerate(frame):
            out[:, i] = np.where(frame[c].isin(self.keep_[i]), frame[c], "other")
        return out


def build_preprocessor(preprocessing_config: dict, target_type: str = "binary") -> ColumnTransformer:
    """Numeric: median-impute + winsorize + robust-scale. Categorical: missing -> its own level + group rare levels + target-encode.

    The column lists come from `preprocessing_config["numeric_features"]` / `["categorical_features"]`.
    `target_type` is "binary" (classification) or "continuous" (regression): it picks the TargetEncoder
    cross-fitting splitter. These are the adopted choices (the alternatives were tested and did not help).
    """
    seed = preprocessing_config.get("random_state", 42)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed) if target_type == "binary" \
        else KFold(5, shuffle=True, random_state=seed)
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", ClipOutliers(lower=preprocessing_config.get("outlier_lower", 0.0),
                              upper=preprocessing_config.get("outlier_upper", 1.0))),
        ("scale", RobustScaler()),
    ])

    # "constant" imputes missing categories as their own level (categorical_fill_value).
    categorical_steps = [("impute", SimpleImputer(
        strategy=preprocessing_config.get("categorical_strategy", "constant"),
        fill_value=preprocessing_config.get("categorical_fill_value", "missing"),
    ))]
    if preprocessing_config.get("min_level_count"):
        categorical_steps.append(("group", RareLevelGrouper(min_count=preprocessing_config["min_level_count"])))
    categorical_steps.append(("encode", TargetEncoder(target_type=target_type, cv=cv)))

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", Pipeline(categorical_steps), preprocessing_config["categorical_features"]),
    ])
