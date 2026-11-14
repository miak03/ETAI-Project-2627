"""Build the preprocessing, feature-selection and modelling pipeline (classification and regression)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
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
from sklearn.utils.validation import has_fit_parameter

from src.customer_features import CustomerRepeatRate, RareLevelsByCustomers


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


class LogColumns(BaseEstimator, TransformerMixin):
    """log1p of the flagged columns (clipped at 0 first), applied to the imputed numeric block.

    `mask` is a list of booleans aligned with the numeric columns; the other columns pass through.
    """

    def __init__(self, mask=None):
        self.mask = mask

    def fit(self, X, y=None):
        self.mask_ = np.asarray(self.mask, dtype=bool)
        if len(self.mask_) != np.shape(X)[1]:
            raise ValueError("LogColumns: the number of numeric columns changed after imputation")
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        X[:, self.mask_] = np.log1p(np.clip(X[:, self.mask_], 0, None))
        return X


def build_preprocessor(preprocessing_config: dict, numeric_features: list, categorical_features: list,
                       target_type: str = "binary") -> ColumnTransformer:
    """Numeric: median impute + winsorize + robust scale.
    Categorical: impute + (group rare levels) + target encode.

    `target_type` is "binary" (classification) or "continuous" (regression): it picks the
    TargetEncoder mode and the internal cross-fitting splitter (StratifiedKFold vs KFold).
    """
    cv = StratifiedKFold(5, shuffle=True, random_state=preprocessing_config.get("random_state", 42)) \
        if target_type == "binary" else \
        KFold(5, shuffle=True, random_state=preprocessing_config.get("random_state", 42))

    # Columns in preprocessing.log_columns get log1p (clipped at 0) after imputing, before winsorizing.
    log_columns = set(preprocessing_config.get("log_columns") or [])
    log_mask = [c in log_columns for c in numeric_features]
    numeric_steps = [("impute", SimpleImputer(strategy=preprocessing_config.get("numeric_strategy", "median")))]
    if any(log_mask):
        numeric_steps.append(("log", LogColumns(mask=log_mask)))
    numeric_pipeline = Pipeline(numeric_steps + [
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
        if isinstance(X, __import__("pandas").DataFrame):
            return X.loc[:, self.support_]
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        if indices:
            return np.where(self.support_)[0]
        return self.support_


def build_model(model_config: dict):
    """Instantiate a classifier or regressor from its class name and params."""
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
        "DummyRegressor": DummyRegressor,
        "RandomForestRegressor": RandomForestRegressor,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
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


class SmearedPipeline(Pipeline):
    """Regression pipeline trained on log1p(spend) whose EUR predictions are multiplied by a smearing factor.

    Back-transforming a log-scale prediction gives roughly the median, not the mean. The factor is
    mean(exp(residual)) of the training rows (residual = log1p(y) - prediction), so
    expm1(prediction) * factor corrects the bias. It is recomputed on every fit (per fold, leak-safe).
    With smear=False it behaves like a plain Pipeline.
    """

    def __init__(self, steps, *, memory=None, verbose=False, smear=False):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.smear = smear

    def fit(self, X, y=None, **params):
        super().fit(X, y, **params)
        if self.smear:
            self.smear_factor_ = float(np.mean(np.exp(np.asarray(y, dtype=float) - super().predict(X))))
        return self

    def predict(self, X, **params):
        pred = super().predict(X, **params)
        if self.smear:
            pred = np.log1p(np.expm1(pred) * self.smear_factor_)
        return pred


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict | None = None,
                   target_type: str = "binary", customer_column: str | None = None,
                   repeat_rate: dict | None = None, customer_levels: dict | None = None,
                   smearing: bool = False) -> Pipeline:
    """Full pipeline: (customer repeat rate) -> preprocess -> (optional) feature selection -> model.

    `target_type` is "binary" (classification) or "continuous" (regression).
    Pass customer_column to weight training rows by 1 / (rows of that customer).
    Pass repeat_rate={"m", "customer_column", "date_column"} to add the customer repeat-rate features as
    the first step (fitted per fold; classification only).
    Pass customer_levels={"min_customers", "columns", "customer_column"} to group the levels of those
    categorical columns that fewer than min_customers distinct customers hold into "other" (per fold).
    """
    regression = target_type == "continuous"
    steps = []
    if customer_levels:
        steps.append(("levels", RareLevelsByCustomers(
            min_customers=customer_levels["min_customers"], columns=customer_levels["columns"],
            customer_column=customer_levels["customer_column"],
        )))
    if repeat_rate:
        steps.append(("repeat", CustomerRepeatRate(
            m=repeat_rate["m"], customer_column=repeat_rate["customer_column"],
            date_column=repeat_rate["date_column"],
        )))
    steps += [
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
    if smearing:
        return SmearedPipeline(steps, smear=True)
    return CustomerWeightedPipeline(steps, customer_column=customer_column)
