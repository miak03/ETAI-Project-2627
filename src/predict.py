"""Prediction with the saved models (never trains): shared by the predict and client commands.

Coherence between the two tasks: the regressor was trained only on customers who returned, so it is
only applied to the purchases the classifier predicts will return; for the others the expected spend
is 0.
"""
import numpy as np
import pandas as pd

from src.data import build_X, load_scoring_data
from src.results import load_model


def load_models(config: dict) -> tuple:
    """(classifier bundle, regressor bundle) saved by `train`."""
    return load_model(config["output"]["classifier_path"]), load_model(config["output"]["regressor_path"])


def model_inputs(raw: pd.DataFrame, config: dict) -> tuple:
    """(cleaned rows, model-ready columns) for new purchases: shared by the predictions and the explanations."""
    data_config = config["data"]
    rows = load_scoring_data(raw, config)
    drop = [data_config["target"], config["regression"]["target"], *data_config.get("drop_columns", [])]
    return rows, build_X(rows, config, drop, keep_customer=True)


def to_eur(pred, log_target: bool = True) -> np.ndarray:
    """Model output -> predicted spend in EUR (the regressor trains on log1p(spend); never below 0)."""
    pred = np.asarray(pred, dtype=float)
    return np.clip(np.expm1(pred) if log_target else pred, 0, None)


def predict_purchases(raw: pd.DataFrame, config: dict, classifier: dict, regressor: dict | None) -> pd.DataFrame:
    """For every purchase: probability of returning, decision at the saved threshold, expected spend.

    `raw` has the columns of test.csv (one row per purchase). Rows are cleaned with the same row-wise
    rules as training and are never dropped; each row is predicted on its own.
    """
    data_config = config["data"]
    rows, X = model_inputs(raw, config)

    prob = classifier["pipeline"].predict_proba(X)[:, 1]
    decision = (prob >= classifier["threshold"]).astype(int)
    spend = np.zeros(len(X))
    if regressor is not None and decision.any():
        pred = regressor["pipeline"].predict(X[decision == 1])
        spend[decision == 1] = to_eur(pred, bool(regressor.get("log_target")))
    return pd.DataFrame({data_config["id_column"]: rows[data_config["id_column"]].to_numpy(),
                         "probability": prob, data_config["target"]: decision,
                         config["regression"]["target"]: spend})
