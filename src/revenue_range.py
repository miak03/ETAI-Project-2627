"""Range for the total revenue of the next 90 days, by simulation (reports/CONFORMAL.md).

For every simulated 90-day period and every customer (purchase) i:
  returns_i ~ Bernoulli(calibrated probability p_i)
  if it returns: spend_i = back-transform( log-scale prediction_i + e ), with e one past out-of-fold log-scale error drawn at random
                 (recent errors more likely: the same exponential weights as the weighted conformal intervals)
and the whole period's total is multiplied by ONE shared market factor m (mean 1, lognormal with the spread of the log change of the average spend between
consecutive past time blocks), because customers are not independent: drift in the spending level hits everyone at once.
Total = sum over customers. The result is the distribution of the total over many periods (median and an 80% range).
"""
import numpy as np
import pandas as pd

from src.bias_correction import to_eur
from src.conformal import decay_weights


def market_sigma(dates, spend, block_days: int = 90, min_block: int = 30, correct_noise: bool = False) -> float:
    """Std of the log change of the average spend between consecutive `block_days` blocks of the past (the spread of the market level).

    Blocks with fewer than `min_block` spends are ignored. The block averages of a heavy-tailed spend carry sampling noise too, so the plain spread
    overstates the real drift (the range comes out wide). correct_noise=True subtracts the sampling variance of the two block means (delta method:
    var(spend) / (n * mean^2) of each block) from the variance of the changes.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    s = pd.Series(np.asarray(spend, dtype=float))
    ok = s.notna() & (s > 0)
    block = ((d[ok] - d[ok].min()).dt.days // block_days)
    grouped = s[ok].groupby(block)
    stats_ = pd.DataFrame({"n": grouped.size(), "mean": grouped.mean(), "var": grouped.var(ddof=1)})
    stats_ = stats_[stats_.n >= min_block]
    stats_ = stats_[stats_.index.to_series().diff().fillna(1) == 1]                 # consecutive blocks only
    if len(stats_) < 3:
        return 0.0
    change = np.log(stats_["mean"].to_numpy()[1:] / stats_["mean"].to_numpy()[:-1])
    variance = np.var(change, ddof=1)
    if correct_noise:
        rel = (stats_["var"] / (stats_["n"] * stats_["mean"] ** 2)).to_numpy()
        variance = max(variance - float(np.mean(rel[1:] + rel[:-1])), 0.0)
    return float(np.sqrt(variance))


def simulate_totals(prob, pred, errors, error_weights=None, method: str = "none", factor: float = 1.0, log_target: bool = True,
                    sigma_market: float = 0.0, n_sims: int = 10000, seed: int = 42, chunk: int = 500,
                    error_groups=None, customer_groups=None) -> np.ndarray:
    """`n_sims` simulated totals (EUR). prob: probability of returning per customer; pred: model output (fit scale) of the spend if returning;
    errors: past out-of-fold errors on the fit scale (real - predicted); error_weights: how likely each error is drawn (default equal);
    sigma_market: log spread of the shared market factor (0 = no common factor).
    error_groups / customer_groups (optional, integer labels, e.g. the quintile of the predicted spend): a customer draws only among the past errors of
    its own group ("matched" draws). The log-scale errors depend on the predicted level (low predictions are too low, high ones too high), so pooled draws
    overstate the total; matched draws keep that structure."""
    rng = np.random.default_rng(seed)
    prob, pred = np.asarray(prob, dtype=float), np.asarray(pred, dtype=float)
    errors = np.asarray(errors, dtype=float)
    weights = np.ones(len(errors)) if error_weights is None else np.asarray(error_weights, dtype=float)
    pools = [(np.arange(len(prob)), np.arange(len(errors)))] if error_groups is None else [
        (np.where(np.asarray(customer_groups) == g)[0], np.where(np.asarray(error_groups) == g)[0]) for g in np.unique(customer_groups)]
    totals = np.empty(n_sims)
    for start in range(0, n_sims, chunk):
        m = min(chunk, n_sims - start)
        returns = rng.random((m, len(prob))) < prob
        e = np.empty((m, len(prob)))
        for customers, pool in pools:
            if not len(customers):
                continue
            pool_w = weights[pool] / weights[pool].sum()
            e[:, customers] = errors[pool][rng.choice(len(pool), size=(m, len(customers)), p=pool_w)]
        spend = to_eur(pred + e, method, factor, log_target)
        total = (returns * spend).sum(axis=1)
        if sigma_market > 0:
            total = total * np.exp(sigma_market * rng.standard_normal(m) - sigma_market ** 2 / 2)
        totals[start:start + m] = total
    return totals


def expected_total(prob, pred, errors, error_weights=None, method: str = "none", factor: float = 1.0, log_target: bool = True,
                   error_groups=None, customer_groups=None) -> float:
    """The mean of the simulated total without simulation: sum of p_i x (weighted mean over the past errors of the back-transformed spend)."""
    errors = np.asarray(errors, dtype=float)
    w_all = np.ones(len(errors)) if error_weights is None else np.asarray(error_weights, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mean_spend = np.empty(len(pred))
    for i, p in enumerate(pred):
        pool = np.arange(len(errors)) if error_groups is None else np.where(np.asarray(error_groups) == np.asarray(customer_groups)[i])[0]
        w = w_all[pool] / w_all[pool].sum()
        mean_spend[i] = (w * to_eur(p + errors[pool], method, factor, log_target)).sum()
    return float((np.asarray(prob, dtype=float) * mean_spend).sum())


def level_groups(pred_reference, pred, n_groups: int = 5):
    """Group labels (0..n_groups-1) of predictions `pred` by the quantile edges of the reference (out-of-fold) predictions."""
    edges = np.quantile(np.asarray(pred_reference, dtype=float)[~np.isnan(pred_reference)], np.linspace(0, 1, n_groups + 1)[1:-1])
    return np.searchsorted(edges, np.asarray(pred, dtype=float), side="right")


def revenue_range(totals, level: float = 0.8) -> dict:
    """Median and the central `level` range of simulated totals."""
    low, high = np.quantile(totals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"median": float(np.median(totals)), "low": float(low), "high": float(high), "level": level}


def error_weights_for(dates, half_life_days) -> np.ndarray:
    """Draw probabilities of the past errors: the conformal decay weights counted back from the latest error date."""
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return decay_weights(d, d.max(), half_life_days)


# --------------------------------------------------------------------------------------------------
# What the saved regressor stores, and the range for a set of customers
# --------------------------------------------------------------------------------------------------

def revenue_inputs(oof, y_fit, dates, spend_eur, half_life_days, correct_noise: bool = True, block_days: int = 90) -> dict:
    """The out-of-fold facts the revenue simulation needs, stored in the regressor bundle ("revenue_simulation") at train time:
    the past errors (real - predicted, fit scale), their dates and predictions (for the matched draws), and the market spread."""
    oof, y_fit = np.asarray(oof, dtype=float), np.asarray(y_fit, dtype=float)
    ok = ~np.isnan(oof)
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return {"errors": (y_fit - oof)[ok], "error_dates": d[ok].to_numpy(), "error_pred": oof[ok], "half_life_days": half_life_days,
            "sigma_market": market_sigma(d, np.asarray(spend_eur, dtype=float), block_days, correct_noise=correct_noise),
            "sigma_market_plain": market_sigma(d, np.asarray(spend_eur, dtype=float), block_days, correct_noise=False)}


def simulate_for_bundle(regressor: dict, prob, pred, settings: dict | None = None, use_market_factor: bool = True) -> np.ndarray:
    """Simulated totals for customers with probability `prob` of returning and spend model output `pred` (fit scale), from a saved regressor bundle
    that has a "revenue_simulation" block. settings: the config's `conformal` block (simulations, simulation_errors 'matched' | 'pooled', seed)."""
    settings = settings or {}
    sim = regressor["revenue_simulation"]
    weights = error_weights_for(sim["error_dates"], sim["half_life_days"])
    kw = {}
    if settings.get("simulation_errors", "matched") == "matched":
        kw = dict(error_groups=level_groups(sim["error_pred"], sim["error_pred"]), customer_groups=level_groups(sim["error_pred"], pred))
    return simulate_totals(prob, pred, sim["errors"], weights, regressor.get("bias_correction", "none"), regressor.get("bias_factor", 1.0),
                           bool(regressor.get("log_target", True)), sim["sigma_market"] if use_market_factor else 0.0,
                           int(settings.get("simulations", 10000)), int(settings.get("seed", 42)), **kw)
