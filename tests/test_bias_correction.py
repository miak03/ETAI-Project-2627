"""Bias correction of the regressor: the factors, and that the factor is stored in the bundle and applied at prediction."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import bias_correction as bc
from src.experiment import assess_regressor


def _heavy_tail(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    spend = np.exp(6 + 0.8 * x + rng.normal(0, 1.0, n))            # lognormal around exp(6 + 0.8 x): the median is far below the mean
    return x, spend


def test_plain_back_transform_underestimates_and_both_corrections_fix_the_total():
    x, spend = _heavy_tail()
    pred = np.log1p(np.exp(6 + 0.8 * x))                            # the perfect log-scale (median) model
    assert bc.to_eur(pred).sum() < 0.8 * spend.sum()                # about exp(-0.5) of the real total
    for method in ("smearing", "ratio"):
        factor = bc.estimate_factor(method, spend, pred)
        assert factor > 1.0
        assert abs(bc.to_eur(pred, method, factor).sum() / spend.sum() - 1) < 0.05
    assert bc.estimate_factor("none", spend, pred) == 1.0
    assert abs(bc.to_eur(pred, "ratio", bc.estimate_factor("ratio", spend, pred)).sum() - spend.sum()) < 1e-6 * spend.sum()   # exact by construction


def test_to_eur_formulas_and_never_negative():
    assert bc.to_eur(np.log1p(100.0)) == pytest.approx(100.0)
    assert bc.to_eur(np.log1p(100.0), "ratio", 1.5) == pytest.approx(150.0)
    assert bc.to_eur(np.log1p(100.0), "smearing", 1.5) == pytest.approx(101 * 1.5 - 1)
    assert bc.to_eur(np.array([-5.0]), log_target=False)[0] == 0.0
    assert bc.to_eur(np.array([200.0]), "ratio", 1.2, log_target=False)[0] == pytest.approx(240.0)
    with pytest.raises(ValueError):
        bc.estimate_factor("smearing", [1.0], [1.0], log_target=False)


def _ctx(method, seed=0):
    x, spend = _heavy_tail(900, seed)
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": x, "b": rng.normal(size=len(x))})
    y = pd.Series(spend)
    n = len(X)
    cv = [(np.arange(0, 300), np.arange(300, 450)), (np.arange(0, 450), np.arange(450, 600)), (np.arange(0, 600), np.arange(600, 750))]
    config = {"regression": {"models": [{"name": "linear_regression", "class": "LinearRegression", "params": {}}],
                             "metrics": ["neg_rmse_eur", "neg_mae_eur", "r2_eur"], "selection_metric": "neg_rmse_eur", "log_target": True,
                             "bias_correction": method, "tuning": {"enabled": False}, "feature_selection": {"enabled": False}}}
    return {"config": config, "cv": cv, "X_train": X.iloc[:750], "y_train": y.iloc[:750], "X_holdout": X.iloc[750:], "y_holdout": y.iloc[750:],
            "prep": {"numeric_features": ["a", "b"], "categorical_features": [], "random_state": 0}}


def test_the_factor_is_stored_with_the_assessment_and_applied_to_predictions():
    plain, ratio = (assess_regressor(_ctx(m), "linear_regression", log=lambda *a: None) for m in ("none", "ratio"))
    assert plain["bias_correction"] == "none" and plain["bias_factor"] == 1.0
    assert ratio["bias_correction"] == "ratio" and ratio["bias_factor"] > 1.0
    ctx = _ctx("ratio")
    assert ratio["bias_factor"] == pytest.approx(bc.estimate_factor("ratio", ctx["y_train"].to_numpy(), ratio["oof"]))
    # the bundle train() builds carries the method and the factor, and predicting through it applies them
    bundle = {"pipeline": ratio["pipeline"], "log_target": ratio["log_target"], "bias_correction": ratio["bias_correction"], "bias_factor": ratio["bias_factor"]}
    raw_pred = ratio["pipeline"].predict(ctx["X_holdout"])
    assert np.allclose(bc.bundle_eur(bundle, raw_pred), np.expm1(raw_pred) * ratio["bias_factor"])
    assert bc.bundle_eur({**bundle, "bias_correction": "none"}, raw_pred).sum() < bc.bundle_eur(bundle, raw_pred).sum()
    # the hold-out metrics of the assessment use the corrected predictions
    assert ratio["holdout"]["rmse"] != plain["holdout"]["rmse"]
    # the corrected CV scores replace the plain ones (folds scored with a factor from the other folds)
    assert not np.allclose(ratio["fold_scores"]["validation"], ratio["fold_scores_uncorrected"]["validation"])
    # an old bundle without the keys behaves like "none"
    assert np.allclose(bc.bundle_eur({"log_target": True}, raw_pred), np.clip(np.expm1(raw_pred), 0, None))


def test_saved_regressor_bundle_has_the_factor_keys():
    from src.config import load_config
    path = Path(load_config("config.yaml")["output"]["regressor_path"])
    if not path.exists():
        pytest.skip("models not trained")
    bundle = joblib.load(path)
    if "bias_correction" not in bundle:
        pytest.skip("saved regressor predates the bias-correction option (retrain the regressor)")
    assert bundle["bias_correction"] in bc.METHODS and bundle["bias_factor"] > 0
    assert bundle["bias_correction"] != "none" or bundle["bias_factor"] == 1.0
