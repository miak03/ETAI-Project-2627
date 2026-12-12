"""Conformal intervals: contain the point prediction, ~nominal coverage on exchangeable data, weighted with an infinite half-life = plain."""
import numpy as np
import pandas as pd

from src.conformal import choose_half_life, conformal_interval, conformal_quantile, decay_weights, fit_conformal


def _exchangeable(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    truth = 2 * x + rng.normal(scale=0.7, size=n)
    return 2 * x, truth                                   # (prediction, truth): errors are i.i.d. normal


def test_plain_split_conformal_reaches_the_nominal_coverage_on_exchangeable_data():
    cover = []
    for seed in range(40):
        pred, truth = _exchangeable(1200, seed)
        q = conformal_quantile(np.abs(truth[:600] - pred[:600]), 0.8)
        cover.append(np.mean(np.abs(truth[600:] - pred[600:]) <= q))
    assert abs(np.mean(cover) - 0.8) < 0.01 and min(cover) > 0.7


def test_quantile_is_the_ceil_n_plus_1_th_smallest_score_and_infinite_when_too_few_points():
    scores = np.arange(1.0, 10.0)                         # n = 9
    assert conformal_quantile(scores, 0.8) == 8.0         # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(scores, 0.95) == np.inf     # ceil(10 * 0.95) = 10 > 9


def test_weighted_with_an_infinite_half_life_equals_the_plain_version():
    pred, truth = _exchangeable(500, 1)
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    bundle_plain = fit_conformal(pred, truth, dates, half_life_days=None)
    bundle_inf = fit_conformal(pred, truth, dates, half_life_days=np.inf)
    assert bundle_inf["weighted"] == bundle_inf["plain"] == bundle_plain["plain"]
    assert np.allclose(decay_weights(dates, dates.max(), np.inf), 1.0)


def test_recent_errors_count_more_when_the_half_life_is_short():
    dates = pd.date_range("2020-01-01", periods=400, freq="D")
    scores = np.r_[np.full(300, 0.1), np.full(100, 2.0)]                 # old errors small, recent errors large (drift)
    w = decay_weights(dates, dates.max(), 30)
    assert w[-1] == 1.0 and w[0] < 1e-3
    assert conformal_quantile(scores, 0.7, w) > conformal_quantile(scores, 0.7)       # the weighted interval widens with the drift


def test_interval_contains_the_point_prediction_and_is_in_eur():
    pred_log = np.log1p(np.array([50.0, 800.0, 12000.0]))
    bundle = {"log_target": True, "conformal": {"default": "weighted", "level": 0.8, "plain": {"0.8": 0.9}, "weighted": {"0.8": 0.7}}}
    low, high = conformal_interval(bundle, pred_log)
    point = np.expm1(pred_log)
    assert (low <= point).all() and (point <= high).all() and (low >= 0).all()
    assert np.allclose(high, np.expm1(pred_log + 0.7))
    wide_low, wide_high = conformal_interval(bundle, pred_log, version="plain")
    assert (wide_high > high).all() and (wide_low < low).all()
    assert conformal_interval({"log_target": True}, pred_log) == (None, None)


def test_half_life_is_chosen_on_the_cv_folds_and_prefers_short_memory_under_drift():
    n = 1500
    dates = pd.Series(pd.date_range("2018-01-01", periods=n, freq="D"))
    rng = np.random.default_rng(0)
    scale = np.linspace(0.3, 2.0, n)                                       # the error scale grows over time
    truth = rng.normal(scale=scale)
    pred = np.zeros(n)
    cv = [(np.arange(0, s), np.arange(s, s + 250)) for s in range(250, 1500, 250)]
    oof = np.full(n, np.nan)
    for _, va in cv:
        oof[va] = pred[va]
    best, table = choose_half_life(oof, truth, dates, cv, 0.8, candidates=(30, 120, 480, np.inf))
    plain = table[table.half_life_days == np.inf].iloc[0]
    assert best < np.inf and table.set_index("half_life_days").loc[best, "mean_abs_gap"] < plain.mean_abs_gap
    assert plain.mean_coverage < 0.8                                         # plain conformal under-covers when the errors drift upwards
