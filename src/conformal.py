"""Split conformal prediction intervals for the spend of a returning customer (reports/CONFORMAL.md).

The regressor predicts log1p(spend). Its out-of-fold errors on the date-gap folds (returners only) are the calibration scores
    score = |log1p(real spend) - log-scale prediction|
and the interval of a new prediction is  expm1(prediction -/+ q)  (with the regressor's bias correction, if any), where q is a quantile of the scores.

plain     q = the ceil((n + 1) * level)-th smallest score: split conformal prediction, valid when the scores are exchangeable (no drift).
weighted  the same quantile of the WEIGHTED scores, weight = 0.5 ** (age / half_life_days) with the age of the calibration point measured from the latest
          calibration date, and one extra point of weight 1 at +infinity for the new prediction: conformal prediction beyond exchangeability
          (Barber, Candes, Ramdas & Tibshirani, 2023, Annals of Statistics, "Conformal prediction beyond exchangeability"), which trusts recent errors more
          when the errors drift. An infinite half-life gives all points weight 1, i.e. the plain version.
Both quantiles (levels 0.8 and 0.9) are stored in the saved regressor bundle ("conformal") at train time.
"""
import numpy as np
import pandas as pd

from src.bias_correction import to_eur

LEVELS = (0.8, 0.9)


def decay_weights(dates, reference, half_life_days) -> np.ndarray:
    """0.5 ** (age / half_life) for calibration points dated `dates`, age counted back from `reference` (never below 0)."""
    n = len(dates)
    if half_life_days is None or np.isinf(half_life_days):
        return np.ones(n)
    age = (pd.Timestamp(reference) - pd.to_datetime(pd.Series(np.asarray(dates)))).dt.total_seconds().to_numpy() / 86400.0
    return 0.5 ** (np.clip(age, 0, None) / float(half_life_days))


def conformal_quantile(scores, level: float, weights=None) -> float:
    """The `level` quantile of the (weighted) calibration scores plus a point mass of weight 1 at +infinity (the new, unseen point).

    With equal weights this is the classical split-conformal quantile: the ceil((n + 1) * level)-th smallest score (infinity if that exceeds n).
    """
    scores = np.asarray(scores, dtype=float)
    w = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(scores, kind="stable")
    scores, w = scores[order], w[order]
    cumulative = np.cumsum(w) / (w.sum() + 1.0)
    index = int(np.searchsorted(cumulative, level - 1e-12, side="left"))
    return float(scores[index]) if index < len(scores) else float("inf")


def fit_conformal(oof, y_fit, dates, half_life_days=None, levels=LEVELS, default: str = "weighted", level: float = 0.8) -> dict:
    """The quantiles (plain and weighted, per level) from out-of-fold predictions; what the saved regressor bundle stores.

    oof / y_fit: out-of-fold predictions and real values on the fit scale (log1p spend); dates: purchase dates of the same rows.
    """
    oof, y_fit = np.asarray(oof, dtype=float), np.asarray(y_fit, dtype=float)
    ok = ~np.isnan(oof)
    scores, dates = np.abs(y_fit[ok] - oof[ok]), pd.to_datetime(pd.Series(np.asarray(dates)))[ok]
    reference = dates.max()
    weights = decay_weights(dates, reference, half_life_days)
    return {"default": default, "level": level, "half_life_days": half_life_days, "n_calibration": int(ok.sum()), "reference_date": reference,
            "plain": {str(l): conformal_quantile(scores, l) for l in levels},
            "weighted": {str(l): conformal_quantile(scores, l, weights) for l in levels}}


def conformal_interval(bundle: dict, pred, level: float | None = None, version: str | None = None) -> tuple:
    """(lower, upper) spend in EUR for model outputs `pred` (fit scale) from a saved regressor bundle; None if the bundle has no conformal block."""
    conformal = bundle.get("conformal")
    if not conformal:
        return None, None
    level = conformal["level"] if level is None else level
    q = conformal[version or conformal["default"]][str(level)]
    pred = np.asarray(pred, dtype=float)
    method, factor, log_target = bundle.get("bias_correction", "none"), bundle.get("bias_factor", 1.0), bool(bundle.get("log_target"))
    return to_eur(pred - q, method, factor, log_target), to_eur(pred + q, method, factor, log_target)


def choose_half_life(oof, y_fit, dates, cv, level: float = 0.8, candidates=(60, 120, 240, 480, 960, np.inf)) -> tuple:
    """Pick the half-life on the CV folds only: calibrate each fold k >= 2 with the out-of-fold scores of the EARLIER folds (weights counted back
    from the start of fold k) and look at the coverage of fold k. Returns (best half-life, table); best = the smallest mean |coverage - level|
    over the folds, ties to the narrower intervals (smaller mean quantile)."""
    oof, y_fit = np.asarray(oof, dtype=float), np.asarray(y_fit, dtype=float)
    dates = pd.to_datetime(pd.Series(np.asarray(dates)))
    scores = np.abs(y_fit - oof)
    rows = []
    for half_life in candidates:
        coverage, quantiles = [], []
        for k in range(1, len(cv)):
            earlier = np.concatenate([va for _, va in cv[:k]])
            earlier = earlier[~np.isnan(scores[earlier])]
            here = cv[k][1][~np.isnan(scores[cv[k][1]])]
            if not len(earlier) or not len(here):
                continue
            reference = dates.iloc[here].min()
            w = decay_weights(dates.iloc[earlier], reference, half_life)
            q = conformal_quantile(scores[earlier], level, w)
            coverage.append(float(np.mean(scores[here] <= q)))
            quantiles.append(q)
        rows.append({"half_life_days": half_life, "mean_coverage": float(np.mean(coverage)), "mean_abs_gap": float(np.mean(np.abs(np.array(coverage) - level))),
                     "min_fold_coverage": float(np.min(coverage)), "mean_quantile": float(np.mean(quantiles)), "folds": len(coverage)})
    table = pd.DataFrame(rows)
    best = table.sort_values(["mean_abs_gap", "mean_quantile"]).iloc[0]["half_life_days"]
    return float(best), table
