"""Probability calibration of the classifier, and the reliability numbers behind reports/CALIBRATION.md.

A calibrated probability means "of the purchases scored 0.7, about 70% return". The calibrator is a
CalibratedClassifierCV (sigmoid = Platt scaling, or isotonic) fitted on the out-of-fold probabilities of the
date-gap folds (training part only), then applied to the raw probability of the final model. Both methods are
monotone, so the ranking and the decisions at a re-optimised threshold stay the same: the decision threshold of
the deployed model keeps using the raw probabilities (see config `calibration`); the calibrated probability is
for quantities that multiply a probability (the dashboard's value-weighted spend).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss


class _Scores(ClassifierMixin, BaseEstimator):
    """A 'classifier' whose input is already its probability (one column), so only the calibrator is fitted."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.clip(np.ravel(np.asarray(X, dtype=float)), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (np.ravel(np.asarray(X, dtype=float)) >= 0.5).astype(int)


class ProbabilityCalibrator:
    """Raw probability -> calibrated probability (method "sigmoid" or "isotonic")."""

    def __init__(self, method: str):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(f"calibration.method must be 'sigmoid', 'isotonic' or null, not {method!r}")
        self.method = method

    def fit(self, prob, y) -> "ProbabilityCalibrator":
        prob, y = np.asarray(prob, dtype=float), np.asarray(y)
        ok = ~np.isnan(prob)
        scores = prob[ok].reshape(-1, 1)
        self.model_ = CalibratedClassifierCV(FrozenEstimator(_Scores().fit(scores, y[ok])), method=self.method)
        self.model_.fit(scores, y[ok])
        return self

    TIE_BREAK = 1e-4    # slope added inside isotonic steps (at most 0.01 percentage points)

    def predict(self, prob) -> np.ndarray:
        """Calibrated probabilities, strictly increasing in the raw probability.

        An isotonic fit is a step function: different raw probabilities share one calibrated value, so a
        step that contains the decision threshold would make "calibrated >= calibrated threshold" disagree
        with "raw >= threshold". A tiny slope inside the steps (TIE_BREAK x the raw probability, below the
        displayed precision) keeps the order of the raw probabilities, so the comparison always matches
        the decision. Sigmoid is strictly increasing already.
        """
        prob = np.asarray(prob, dtype=float)
        out = np.full(prob.shape, np.nan)
        ok = ~np.isnan(prob)
        out[ok] = self.model_.predict_proba(prob[ok].reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            out[ok] = np.minimum(out[ok] + self.TIE_BREAK * prob[ok], 1.0)
        return out


def fit_calibrator(method, oof, y):
    """The calibrator fitted on out-of-fold probabilities, or None when calibration is off."""
    return ProbabilityCalibrator(method).fit(oof, y) if method else None


def calibrated_probability(bundle: dict, prob):
    """Calibrated probability of a classifier bundle (the raw one when the bundle has no calibrator)."""
    calibrator = bundle.get("calibrator")
    return np.asarray(prob, dtype=float) if calibrator is None else calibrator.predict(prob)


def calibrated_threshold(bundle: dict):
    """The decision threshold on the calibrated scale: the calibrator applied to the raw threshold.

    The calibrator is monotone, so "calibrated probability >= calibrated threshold" is the same decision as
    "raw probability >= raw threshold". Without a calibrator it is the raw threshold.
    """
    calibrator = bundle.get("calibrator")
    if calibrator is None:
        return float(bundle["threshold"])
    return float(calibrator.predict(np.array([bundle["threshold"]]))[0])


def format_probability_pair(prob: float, threshold: float) -> tuple:
    """(probability, threshold) as percentages, with enough decimals that two different values never look equal."""
    for digits in (1, 2, 3):
        a, b = f"{prob * 100:.{digits}f}%", f"{threshold * 100:.{digits}f}%"
        if a != b:
            return a, b
    return f"{prob * 100:.2f}%", f"{threshold * 100:.2f}%"     # equal: the case sits right at the threshold ("at or above" returns)


def crossfit_calibrated(oof, y, cv, method: str) -> np.ndarray:
    """Out-of-fold probabilities calibrated honestly: fold k is calibrated by a calibrator fitted on the
    out-of-fold rows of the folds BEFORE it (the first fold has no earlier data and stays NaN)."""
    oof, y = np.asarray(oof, dtype=float), np.asarray(y)
    out = np.full(len(oof), np.nan)
    for k in range(1, len(cv)):
        past = np.concatenate([va for _, va in cv[:k]])
        out[cv[k][1]] = ProbabilityCalibrator(method).fit(oof[past], y[past]).predict(oof[cv[k][1]])
    return out


def reliability_table(y, prob, bins: int = 10) -> pd.DataFrame:
    """Equal-width bins of the predicted probability: rows, mean predicted, observed return rate."""
    y, prob = np.asarray(y), np.asarray(prob, dtype=float)
    ok = ~np.isnan(prob)
    y, prob = y[ok], prob[ok]
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    rows = [{"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((index == b).sum()),
             "mean_predicted": float(prob[index == b].mean()) if (index == b).any() else np.nan,
             "observed_rate": float(y[index == b].mean()) if (index == b).any() else np.nan} for b in range(bins)]
    return pd.DataFrame(rows)


def calibration_scores(y, prob, bins: int = 10) -> dict:
    """Brier score, log-loss, expected calibration error (weighted gap of the reliability bins), mean prediction."""
    y, prob = np.asarray(y), np.asarray(prob, dtype=float)
    ok = ~np.isnan(prob)
    y, prob = y[ok], prob[ok]
    table = reliability_table(y, prob, bins)
    gap = (table.n * (table.mean_predicted - table.observed_rate).abs()).sum() / table.n.sum()
    return {"brier": float(brier_score_loss(y, prob)), "log_loss": float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6))),
            "ece": float(gap), "mean_predicted": float(prob.mean()), "observed_rate": float(y.mean())}
