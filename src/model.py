"""Build the preprocessing, feature-selection and modelling pipeline (classification and regression)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, TargetEncoder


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


class RareLevelGrouper(BaseEstimator, TransformerMixin):
    """Group categorical levels seen fewer than `min_count` times in the training data into "other".

    Levels never seen in training are also mapped to "other" (fitted on the training fold only).
    """

    def __init__(self, min_count: int = 1):
        self.min_count = min_count

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.keep_ = [set(frame[c].value_counts().loc[lambda v: v >= self.min_count].index) for c in frame]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = np.empty(frame.shape, dtype=object)
        for i, c in enumerate(frame):
            out[:, i] = np.where(frame[c].isin(self.keep_[i]), frame[c], "other")
        return out


def build_preprocessor(preprocessing_config: dict, numeric_features: list, categorical_features: list,
                       target_type: str = "binary") -> ColumnTransformer:
    """Numeric: median impute + winsorize + robust scale. Categorical: impute + (group rare levels) + target encode.

    `target_type` is "binary" (classification) or "continuous" (regression): it picks the
    TargetEncoder mode and the internal cross-fitting splitter (StratifiedKFold vs KFold).
    """
    cv = StratifiedKFold(5, shuffle=True, random_state=preprocessing_config.get("random_state", 42)) \
        if target_type == "binary" else \
        KFold(5, shuffle=True, random_state=preprocessing_config.get("random_state", 42))

    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=preprocessing_config.get("numeric_strategy", "median"))),
        ("clip", ClipOutliers(
            lower=preprocessing_config.get("outlier_lower", 0.0),
            upper=preprocessing_config.get("outlier_upper", 1.0),
        )),
        ("scale", RobustScaler()),
    ])

    # "constant" imputes missing categories as their own level (categorical_fill_value).
    categorical_steps = [
        ("impute", SimpleImputer(
            strategy=preprocessing_config.get("categorical_strategy", "most_frequent"),
            fill_value=preprocessing_config.get("categorical_fill_value", "missing"),
        )),
    ]
    if preprocessing_config.get("min_level_count"):
        categorical_steps.append(("group", RareLevelGrouper(min_count=preprocessing_config["min_level_count"])))
    categorical_steps.append(("encode", TargetEncoder(target_type=target_type, cv=cv)))
    categorical_pipeline = Pipeline(categorical_steps)

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


class VoteSelector(BaseEstimator, TransformerMixin):
    """Keep features voted as important by a random forest, gradient boosting and an L1 linear model.

    `regression=True` swaps the three voters for their regressor counterparts (Lasso as the L1 voter).
    """

    def __init__(self, min_votes: int = 2, random_state: int = 42, regression: bool = False):
        self.min_votes = min_votes
        self.random_state = random_state
        self.regression = regression

    def fit(self, X, y):
        if self.regression:
            forest = RandomForestRegressor(
                n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            lasso = Lasso(alpha=0.01, max_iter=2000, random_state=self.random_state).fit(X, y)
            lasso_used = np.abs(lasso.coef_) > 1e-8
        else:
            forest = RandomForestClassifier(
                n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            lasso = LogisticRegression(
                l1_ratio=1.0, C=0.01, solver="liblinear", max_iter=2000, random_state=self.random_state
            ).fit(X, y)
            lasso_used = np.abs(lasso.coef_[0]) > 1e-8

        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + lasso_used.astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():
            # Small folds can leave nobody above the vote threshold: keep the best-voted feature
            # (ties broken by the forest importance) so the model always has something to fit.
            self.support_[np.argmax(self.votes_ + forest.feature_importances_)] = True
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
    """Instantiate the estimator named by `model_config["class"]` with its `params`.

    The name→class mapping keeps the config readable ("LogisticRegression", ...); XGBoost and
    LightGBM are imported lazily only when they are actually used.
    """
    name = model_config["class"]
    params = model_config.get("params", {})
    if name == "XGBClassifier":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    if name == "XGBRegressor":
        from xgboost import XGBRegressor
        return XGBRegressor(**params)
    if name == "LGBMClassifier":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params)
    if name == "LGBMRegressor":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params)
    classes = {
        "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "LinearRegression": LinearRegression,
        "RandomForestRegressor": RandomForestRegressor,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    }
    return classes[name](**params)


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict | None = None,
                   target_type: str = "binary") -> Pipeline:
    """Build the estimator that gets tuned and cross-validated: preprocess -> (optional) select -> model.

    Wrapping every learned step in one `Pipeline` means each fold re-fits preprocessing,
    feature selection and the model together, so nothing is ever fit on validation/test rows.
    `target_type` is "binary" (classification) or "continuous" (regression): it picks the
    TargetEncoder mode and the feature-selector voters.
    """
    regression = target_type == "continuous"
    steps = [
        ("prep", build_preprocessor(
            preprocessing_config,
            preprocessing_config["numeric_features"],
            preprocessing_config["categorical_features"],
            target_type=target_type,
        )),
    ]
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(
            min_votes=selection_config.get("min_votes", 2),
            random_state=selection_config.get("random_state", 42),
            regression=regression,
        )))
    steps.append(("model", build_model(model_config)))
    return Pipeline(steps)
