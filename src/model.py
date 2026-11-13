"""Build the preprocessing and classification pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, TargetEncoder
from sklearn.utils.validation import has_fit_parameter


class ClipOutliers(BaseEstimator, TransformerMixin):
    """Winsorize numeric columns to percentiles fitted on the training data (leak-safe)."""

    def __init__(self, lower: float = 0.0, upper: float = 1.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_ = np.nanpercentile(X, self.lower * 100, axis=0)
        self.upper_ = np.nanpercentile(X, self.upper * 100, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


def build_preprocessor(preprocessing_config: dict, numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """Numeric: median impute + winsorize + robust scale. Categorical: most-frequent + target encode."""
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=preprocessing_config.get("numeric_strategy", "median"))),
        ("clip", ClipOutliers(
            lower=preprocessing_config.get("outlier_lower", 0.0),
            upper=preprocessing_config.get("outlier_upper", 1.0),
        )),
        ("scale", RobustScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=preprocessing_config.get("categorical_strategy", "most_frequent"))),
        ("encode", TargetEncoder(
            target_type="binary",
            cv=StratifiedKFold(5, shuffle=True, random_state=preprocessing_config.get("random_state", 42)),
        )),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


class VoteSelector(BaseEstimator, TransformerMixin):
    """Keep features voted as important by RF, GradientBoosting and L1 logistic regression."""

    def __init__(self, min_votes: int = 2, random_state: int = 42):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        forest = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
        ).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(
            l1_ratio=1.0, C=0.01, solver="liblinear", max_iter=2000, random_state=self.random_state
        ).fit(X, y)
        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.coef_[0]) > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.loc[:, self.support_]
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        if indices:
            return np.where(self.support_)[0]
        return self.support_


def build_model(model_config: dict):
    """Instantiate a classifier from its class name and params."""
    name = model_config["class"]
    params = model_config.get("params", {})
    if name == "XGBClassifier":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    if name == "LGBMClassifier":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params)
    classes = {
        "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    }
    return classes[name](**params)


class CustomerWeightedPipeline(Pipeline):
    """Pipeline that weights each training row by 1 / (rows of its customer in the training part).

    The weights go to the final model only (not the feature selector) and are recomputed on every
    fit, so they only use the rows the pipeline is trained on (leak-safe). `customer_column` must
    be a column of X; the preprocessor ignores it, so it never becomes a feature.
    """

    def __init__(self, steps, *, memory=None, verbose=False, customer_column=None):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.customer_column = customer_column

    def fit(self, X, y=None, **params):
        if self.customer_column and has_fit_parameter(self.steps[-1][1], "sample_weight"):
            counts = X[self.customer_column].map(X[self.customer_column].value_counts())
            weights = 1.0 / counts.to_numpy()
            params[f"{self.steps[-1][0]}__sample_weight"] = weights * len(weights) / weights.sum()
        return super().fit(X, y, **params)


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict | None = None,
                   customer_column: str | None = None) -> Pipeline:
    """Full pipeline: preprocess -> (optional) feature selection -> model.

    Pass customer_column to weight training rows by 1 / (rows of that customer)."""
    steps = [
        ("prep", build_preprocessor(
            preprocessing_config,
            preprocessing_config["numeric_features"],
            preprocessing_config["categorical_features"],
        )),
    ]
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(
            min_votes=selection_config.get("min_votes", 2),
            random_state=selection_config.get("random_state", 42),
        )))
    steps.append(("model", build_model(model_config)))
    return CustomerWeightedPipeline(steps, customer_column=customer_column)
