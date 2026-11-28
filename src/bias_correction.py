"""Bias correction of the regressor's EUR predictions.

The regressor is trained on log1p(spend) and back-transformed with expm1, which gives about the MEDIAN spend of customers like
this one, not the mean; with a heavy-tailed spend the sum of the predictions is then far below the real total. Two corrections
rescale the back-transformed prediction by one number estimated on out-of-fold predictions of the training part (never on the
hold-out):

  smearing  Duan's smearing estimate: spend = exp(prediction) * mean(exp(residual)) - 1, residuals on the log1p scale
  ratio     spend = expm1(prediction) * sum(real spend) / sum(predicted spend)

"none" is the plain back-transform. The factor is stored in the saved regressor bundle ("bias_factor") and applied wherever the
bundle predicts (predict, client, dashboard, evaluate) through `to_eur` / `bundle_eur`.
"""
import numpy as np

METHODS = ("none", "smearing", "ratio")


def to_eur(pred, method: str = "none", factor: float = 1.0, log_target: bool = True) -> np.ndarray:
    """Model output (log1p scale if log_target, else EUR) -> predicted spend in EUR (never below 0), with the correction."""
    pred = np.asarray(pred, dtype=float)
    if log_target:
        out = np.exp(pred) * factor - 1 if method == "smearing" else np.expm1(pred) * (factor if method == "ratio" else 1.0)
    else:
        out = pred * (factor if method == "ratio" else 1.0)
    return np.clip(out, 0, None)


def estimate_factor(method: str, y_eur, pred, log_target: bool = True) -> float:
    """The correction factor from real spend (EUR) and the model output of the same rows (out-of-fold predictions)."""
    if method not in METHODS:
        raise ValueError(f"regression.bias_correction must be one of {METHODS}, not {method!r}")
    if method == "none":
        return 1.0
    y_eur, pred = np.asarray(y_eur, dtype=float), np.asarray(pred, dtype=float)
    ok = ~np.isnan(pred) & ~np.isnan(y_eur)
    if method == "smearing":
        if not log_target:
            raise ValueError("smearing needs a log target (regression.log_target: true)")
        return float(np.mean(np.exp(np.log1p(y_eur[ok]) - pred[ok])))
    return float(y_eur[ok].sum() / to_eur(pred[ok], "none", 1.0, log_target).sum())


def bundle_eur(bundle: dict, pred) -> np.ndarray:
    """Predicted spend (EUR) of a saved regressor bundle: back-transform plus the stored bias correction (none for old bundles)."""
    return to_eur(pred, bundle.get("bias_correction", "none"), bundle.get("bias_factor", 1.0), bool(bundle.get("log_target")))


def crossfit_eur(method: str, oof, y_eur, cv, log_target: bool = True) -> np.ndarray:
    """Out-of-fold EUR predictions where each fold is corrected with a factor estimated on the OTHER folds' out-of-fold rows only."""
    oof, y_eur = np.asarray(oof, dtype=float), np.asarray(y_eur, dtype=float)
    out = np.full(len(oof), np.nan)
    for k, (_, va) in enumerate(cv):
        others = np.concatenate([v for j, (_, v) in enumerate(cv) if j != k])
        out[va] = to_eur(oof[va], method, estimate_factor(method, y_eur[others], oof[others], log_target), log_target)
    return out


def fold_metrics(method: str, oof, y_eur, cv, metrics: list, log_target: bool = True) -> dict:
    """Per-fold scores ({metric: array}) of the corrected out-of-fold predictions, in the scorers' sign convention (higher is better)."""
    corrected = crossfit_eur(method, oof, y_eur, cv, log_target)
    y_eur = np.asarray(y_eur, dtype=float)
    out = {m: [] for m in metrics}
    for _, va in cv:
        err = corrected[va] - y_eur[va]
        scores = {"neg_rmse_eur": -np.sqrt(np.mean(err ** 2)), "neg_mae_eur": -np.mean(np.abs(err)),
                  "r2_eur": 1 - np.sum(err ** 2) / np.sum((y_eur[va] - y_eur[va].mean()) ** 2)}
        for m in metrics:
            out[m].append(scores[m])
    return {m: np.array(v) for m, v in out.items()}
