"""Cleaning (row-wise rules from the EDA) and the learned preprocessing that lives inside the pipeline.

`clean_data` fixes the data errors before any modelling (rationale in notebooks/miguel_eda.ipynb).
`build_preprocessor` is the part that is *learned* (medians, percentiles, category encodings), so it
sits inside the Pipeline and is re-fitted on the training part of every fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)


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


class CountEncoder(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Replace each category by its share of the training rows (unseen categories -> 0)."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.shares_ = [frame[c].value_counts(normalize=True).to_dict() for c in frame]
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        return np.column_stack([frame[c].map(self.shares_[i]).fillna(0.0).to_numpy(dtype=float)
                                for i, c in enumerate(frame)])


class LogRobustScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Signed log1p on the skewed columns, then (x - median) / IQR, everything learned on the training rows.

    RobustScaler centres and divides but leaves a right-skewed column (spend, counts) skewed, so a few large
    customers still dominate scale-sensitive models (logistic regression, the VoteSelector's L1 voter). Columns
    whose absolute skewness on the training rows is above `skew_threshold` get sign(x) * log(1 + |x|) first
    (defined for negatives and zero); the others are only scaled. Runs after imputation and clipping.
    """

    def __init__(self, skew_threshold: float = 1.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        from scipy.stats import skew
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            skewness = np.nan_to_num(skew(X, axis=0, nan_policy="omit"), nan=0.0)
        self.log_columns_ = np.abs(np.asarray(skewness, dtype=float)) > self.skew_threshold
        logged = self._log(X)
        self.center_ = np.nanmedian(logged, axis=0)
        q75, q25 = np.nanpercentile(logged, [75, 25], axis=0)
        iqr = q75 - q25
        self.scale_ = np.where(iqr > 0, iqr, 1.0)    # a constant column is centred, not divided by 0
        self.n_features_in_ = X.shape[1]
        return self

    def _log(self, X):
        X = X.copy()
        c = self.log_columns_
        X[:, c] = np.sign(X[:, c]) * np.log1p(np.abs(X[:, c]))
        return X

    def transform(self, X):
        check_is_fitted(self, "center_")
        return (self._log(np.asarray(X, dtype=float)) - self.center_) / self.scale_


class ScaledKNNImputer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """KNN imputation on robustly scaled columns, returned in the original units.

    KNN measures distances, so the columns must be on one scale first (the Week 10 class scales before imputing).
    Our pipeline imputes before clipping and scaling, so this imputer scales internally instead: (x - median) / IQR,
    learned on the training rows ignoring the gaps, then KNNImputer, then back to the original units. The rest of
    the numeric pipeline (clipping, the chosen scaler) is unchanged. Like every imputer in the pipeline it learns
    only from the feature columns, never from the target, so it also runs on new purchases.
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.center_ = np.nan_to_num(np.nanmedian(X, axis=0))
            q75, q25 = np.nanpercentile(X, [75, 25], axis=0)
        iqr = np.nan_to_num(q75 - q25)
        self.scale_ = np.where(iqr > 0, iqr, 1.0)
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True).fit((X - self.center_) / self.scale_)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "knn_")
        X = np.asarray(X, dtype=float)
        return self.knn_.transform((X - self.center_) / self.scale_) * self.scale_ + self.center_


# Scalers and encoders by name (config.yaml -> preprocessing.scaler / preprocessing.encoder), as in the practical
# pipeline. The choice was tested on the date-gap folds in notebooks/preprocessing_and_cross_validation.ipynb.
_SCALERS = {"none": lambda: "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler,
            "log_robust": LogRobustScaler}
# Numeric imputers by name (preprocessing.numeric_strategy), as in the Week 10 class. "iterative" is MICE with one
# completed dataset; "random_forest" is the missForest idea (each column predicted from the others by a random
# forest). All of them learn only from the feature columns, never from the target (the label trap of the class),
# so they run unchanged in cross-validation and on new purchases. Tested in notebooks/missing_values.ipynb.
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: ScaledKNNImputer(n_neighbors=cfg.get("knn_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("imputer_max_iter", 10), random_state=seed,
                                                    keep_empty_features=True),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("imputer_n_estimators", 20), min_samples_leaf=5,
                                        n_jobs=-1, random_state=seed),
        max_iter=cfg.get("imputer_forest_iter", 3), random_state=seed, keep_empty_features=True),
}
_ENCODERS = {
    "onehot": lambda target_type, cv: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda target_type, cv: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda target_type, cv: CountEncoder(),
    "target": lambda target_type, cv: TargetEncoder(target_type=target_type, cv=cv),
}


def build_preprocessor(preprocessing_config: dict, target_type: str = "binary") -> ColumnTransformer:
    """Numeric: impute (`numeric_strategy`) + winsorize + scale. Categorical: impute + (group rare levels) + encode.

    The column lists come from `preprocessing_config["numeric_features"]` / `["categorical_features"]`; the
    scaler and encoder are chosen by name (`scaler`: none / standard / minmax / robust / log_robust, default robust;
    `encoder`: onehot / ordinal / count / target, default target). `target_type` is "binary" (classification)
    or "continuous" (regression): it picks the TargetEncoder mode and its internal cross-fitting splitter.
    """
    seed = preprocessing_config.get("random_state", 42)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed) if target_type == "binary" \
        else KFold(5, shuffle=True, random_state=seed)
    scaler_name, encoder_name = preprocessing_config.get("scaler", "robust"), preprocessing_config.get("encoder", "target")
    if scaler_name not in _SCALERS or encoder_name not in _ENCODERS:
        raise ValueError(f"preprocessing.scaler must be one of {list(_SCALERS)} and preprocessing.encoder one of "
                         f"{list(_ENCODERS)} (got {scaler_name!r}, {encoder_name!r})")

    imputer_name = preprocessing_config.get("numeric_strategy", "median")
    if imputer_name not in _NUMERIC_IMPUTERS:
        raise ValueError(f"preprocessing.numeric_strategy must be one of {list(_NUMERIC_IMPUTERS)} (got {imputer_name!r})")
    numeric_pipeline = Pipeline([
        ("impute", _NUMERIC_IMPUTERS[imputer_name](preprocessing_config, seed)),
        ("clip", ClipOutliers(lower=preprocessing_config.get("outlier_lower", 0.0),
                              upper=preprocessing_config.get("outlier_upper", 1.0))),
        ("scale", _SCALERS[scaler_name]()),
    ])

    # "constant" imputes missing categories as their own level (categorical_fill_value).
    categorical_steps = [("impute", SimpleImputer(
        strategy=preprocessing_config.get("categorical_strategy", "most_frequent"),
        fill_value=preprocessing_config.get("categorical_fill_value", "missing"),
    ))]
    if preprocessing_config.get("min_level_count"):
        categorical_steps.append(("group", RareLevelGrouper(min_count=preprocessing_config["min_level_count"])))
    categorical_steps.append(("encode", _ENCODERS[encoder_name](target_type, cv)))

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", Pipeline(categorical_steps), preprocessing_config["categorical_features"]),
    ])
