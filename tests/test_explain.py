"""SHAP additivity: base value + sum of SHAP values = the model's native output, for linear and tree models.

Run with:  python -m pytest tests/test_explain.py
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.explain import LOG_ODDS, LOG_SPEND, PROBABILITY, ModelExplainer, group_map, reasons
from src.model import build_pipeline

PREP = {"numeric_features": ["a", "b", "c", "d"], "categorical_features": ["cat"], "random_state": 0}
MODELS = {
    "LogisticRegression": ({"max_iter": 500}, LOG_ODDS, 1e-6),
    "RandomForestClassifier": ({"n_estimators": 30, "random_state": 0}, PROBABILITY, 1e-2),   # tree SHAP, float32 splits
    "XGBClassifier": ({"n_estimators": 30, "random_state": 0}, LOG_ODDS, 1e-4),
    "HistGradientBoostingClassifier": ({"max_iter": 30, "random_state": 0}, LOG_ODDS, 1e-6),
}


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    X["cat"] = rng.choice(["x", "y", "z"], n)
    logit_y = 1.2 * X.a - 0.8 * X.b + (X.cat == "x") * 0.7
    y = (rng.random(n) < 1 / (1 + np.exp(-logit_y))).astype(int)
    return X, y


@pytest.mark.parametrize("name", list(MODELS))
def test_classifier_additivity(name):
    X, y = _data()
    params, scale, tol = MODELS[name]
    pipe = build_pipeline(PREP, {"class": name, "params": params}).fit(X, y)
    explainer = ModelExplainer({"task": "classification", "pipeline": pipe}, X.sample(80, random_state=0))
    assert explainer.scale == scale
    ex = explainer.explain(X.iloc[:12], check_additivity=False)
    assert np.abs(ex.base + ex.values.sum(1) - ex.output).max() < tol


def test_regressor_additivity_log_scale():
    X, _ = _data()
    y = np.log1p(np.exp(2 + 0.5 * X.a + 0.2 * X.b))
    pipe = build_pipeline(PREP, {"class": "LinearRegression", "params": {}}, target_type="continuous").fit(X, y)
    explainer = ModelExplainer({"task": "regression", "pipeline": pipe, "log_target": True}, X.sample(80, random_state=0))
    assert explainer.scale == LOG_SPEND
    ex = explainer.explain(X.iloc[:12])
    assert np.abs(ex.base + ex.values.sum(1) - ex.output).max() < 1e-8
    assert all(abs(r["factor"] - np.exp(r["shap"])) < 1e-12 for r in reasons(ex, 0, 3))


def test_groups_cover_names():
    assert group_map(["a", "z"], {"g": ["a"]}) == {"a": "g", "z": "other"}


def test_saved_models_additivity():
    """The deployed models, on a few rows of test.csv (skipped when they are not trained yet)."""
    from pathlib import Path
    from src.config import load_config
    from src.data import load_data
    from src.explain import background_rows, scoring_X
    config = load_config("config.yaml")
    paths = [Path(config["output"]["classifier_path"]), Path(config["output"]["regressor_path"])]
    if not all(p.exists() for p in paths):
        pytest.skip("models not trained")
    from src.config import config_hash
    bundles = [joblib.load(p) for p in paths]
    if any(b.get("config_hash") != config_hash(config) for b in bundles):
        pytest.skip("saved models were trained with another config (run python main.py --retrain)")
    X = scoring_X(load_data(config["data"]["test_path"]).head(6), config)
    for bundle, task, tol in zip(bundles, ("classification", "regression"), (1e-2, 1e-6)):
        explainer = ModelExplainer(bundle, background_rows(config, task, 60, 0))
        ex = explainer.explain(X, check_additivity=False)
        assert np.abs(ex.base + ex.values.sum(1) - ex.output).max() < tol, (task, explainer.scale)


def test_cyclical_dates_and_merge():
    """December is next to January on the circle, and a sin / cos pair is shown as one feature with additive SHAP."""
    from src.explain import merge_cyclical
    from src.features import add_date_features
    df = pd.DataFrame({"purchase_date": ["2024-01-15", "2024-12-15", "2024-07-01"]})
    out = add_date_features(df, "purchase_date", cyclical=True)
    assert "purchase_month" not in out and {"purchase_month_sin", "purchase_month_cos", "purchase_dayofweek_cos"} <= set(out)
    jan, dec, jul = (out[["purchase_month_sin", "purchase_month_cos"]].iloc[i].to_numpy() for i in range(3))
    assert np.linalg.norm(jan - dec) < np.linalg.norm(jan - jul)
    assert add_date_features(df, "purchase_date")["purchase_month"].tolist() == [1, 12, 7]
    names, values, Z, raw = merge_cyclical(["purchase_month_sin", "x", "purchase_month_cos"], np.array([[0.1, 0.2, 0.3]]),
                                           np.zeros((1, 3)), out.iloc[[1]].assign(x=1.0)[["purchase_month_sin", "x", "purchase_month_cos"]])
    assert names == ["purchase_month", "x"] and abs(values.sum() - 0.6) < 1e-12 and raw["purchase_month"].iloc[0] == 12
