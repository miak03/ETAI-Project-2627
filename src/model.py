"""Models, feature selection, and the preprocessing + (selection) + model Pipeline factory.

`_MODELS` is the registry: config.yaml names a model by its class (e.g. `XGBClassifier`) and
`build_model` looks it up, so adding an algorithm means one line here and one entry in the config.
"""
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import has_fit_parameter
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import build_preprocessor


_MODELS = {
    # floors: always the most frequent class / the median spend -- every real model must beat them
    "DummyClassifier": DummyClassifier,
    "DummyRegressor": DummyRegressor,
    # classification
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    "XGBClassifier": XGBClassifier,
    "LGBMClassifier": LGBMClassifier,
    # regression
    "LinearRegression": LinearRegression,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "XGBRegressor": XGBRegressor,
    "LGBMRegressor": LGBMRegressor,
}


def build_model(model_config: dict):
    """Instantiate a model from its class name and params."""
    name = model_config["class"]
    if name not in _MODELS:
        raise ValueError(f"Unknown model class: {name}. Options: {list(_MODELS)}")
    return _MODELS[name](**(model_config.get("params") or {}))


class VoteSelector(SelectorMixin, BaseEstimator):
    """Keep the features voted for by at least `min_votes` of three models, fitted on the training rows only.

    A random forest and gradient boosting vote for features with above-average importance, an
    L1-penalised linear model for features it doesn't shrink to zero. `regression=True` swaps the
    voters for their regressor counterparts (Lasso as the L1 voter). If nobody reaches `min_votes`
    (small folds), the best-voted feature is kept so the model always has something to fit.
    """

    def __init__(self, min_votes: int = 2, random_state: int = 42, regression: bool = False):
        self.min_votes = min_votes
        self.random_state = random_state
        self.regression = regression

    def fit(self, X, y):
        if self.regression:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                           random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            lasso = Lasso(alpha=0.01, max_iter=2000, random_state=self.random_state).fit(X, y)
            lasso_used = np.abs(lasso.coef_) > 1e-8
        else:
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear", max_iter=2000,
                                       random_state=self.random_state).fit(X, y)
            lasso_used = np.abs(lasso.coef_[0]) > 1e-8

        self.n_features_in_ = np.shape(X)[1]
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
                       + lasso_used.astype(int))
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():
            self.support_[np.argmax(self.votes_ + forest.feature_importances_)] = True
        return self

    def _get_support_mask(self):
        return self.support_


class CustomerWeightedPipeline(Pipeline):
    """Pipeline that weights each training row by 1 / (rows of its customer in the training part).

    The weights go to the final model only (not the feature selector) and are recomputed on every
    fit, so they only use the rows the pipeline is trained on. `customer_column` must be a column of
    X; the preprocessor ignores it, so it never becomes a feature.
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
    mean(exp(residual)) of the training rows, recomputed on every fit. With smear=False it behaves like
    a plain Pipeline.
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
                   smearing: bool = False, memory=None) -> Pipeline:
    """The estimator that is cross-validated, tuned and refit: preprocess -> (select) -> model.

    Every learned step is re-fitted on the training part of each fold. Step names address
    hyperparameters from outside (`model__max_depth`, `select__min_votes`). `memory` (a folder) caches
    the fitted preprocessing and selection, so tuning the model doesn't refit them in every trial.
    `target_type` is "binary" or "continuous"; `customer_column` turns on customer-weighted training;
    `smearing` (regression on a log target) corrects the back-transformed predictions.
    """
    regression = target_type == "continuous"
    steps = [("prep", build_preprocessor(preprocessing_config, target_type=target_type))]
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state", 42),
                                             regression=regression)))
    steps.append(("model", build_model(model_config)))
    if smearing:
        return SmearedPipeline(steps, smear=True, memory=memory)
    return CustomerWeightedPipeline(steps, customer_column=customer_column, memory=memory)
