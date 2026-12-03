"""Revenue simulation: with the market factor fixed at 1 the median total is close to the sum of expected values; the factor widens the range."""
import numpy as np
import pandas as pd

from src.revenue_range import error_weights_for, expected_total, market_sigma, revenue_range, simulate_totals


def _inputs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.2, 0.95, n)
    pred = rng.normal(6.5, 1.0, n)
    errors = rng.normal(0.0, 0.8, 600)
    return prob, pred, errors


def test_median_total_is_close_to_the_sum_of_expected_values_without_the_market_factor():
    prob, pred, errors = _inputs()
    totals = simulate_totals(prob, pred, errors, sigma_market=0.0, n_sims=6000, seed=1)
    expected = expected_total(prob, pred, errors)
    assert abs(np.median(totals) / expected - 1) < 0.02
    assert abs(totals.mean() / expected - 1) < 0.01


def test_the_market_factor_keeps_the_mean_but_widens_the_range():
    prob, pred, errors = _inputs()
    flat = simulate_totals(prob, pred, errors, sigma_market=0.0, n_sims=6000, seed=2)
    shared = simulate_totals(prob, pred, errors, sigma_market=0.3, n_sims=6000, seed=2)
    assert abs(shared.mean() / flat.mean() - 1) < 0.03                              # the factor has mean one
    width = lambda t: revenue_range(t)["high"] - revenue_range(t)["low"]
    assert width(shared) > 1.5 * width(flat)
    r = revenue_range(shared, 0.8)
    assert r["low"] < r["median"] < r["high"]


def test_recent_errors_are_drawn_more_often_with_decay_weights():
    dates = pd.date_range("2020-01-01", periods=300, freq="D")
    w = error_weights_for(dates, 30)
    assert w[-1] == 1.0 and w[0] < 1e-2
    prob, pred, _ = _inputs(50)
    errors = np.r_[np.full(200, -1.0), np.full(100, 1.0)]                           # old errors negative, recent ones positive
    plain = simulate_totals(prob, pred, errors, n_sims=500, seed=3).mean()
    recent = simulate_totals(prob, pred, errors, error_weights=error_weights_for(dates[-300:], 30), n_sims=500, seed=3).mean()
    assert recent > plain


def test_market_sigma_is_the_spread_of_the_block_to_block_change():
    dates = pd.date_range("2020-01-01", periods=720, freq="D")
    flat = market_sigma(dates, np.full(720, 100.0))
    growth = np.repeat([100.0, 150.0, 100.0, 150.0, 100.0, 150.0, 100.0, 150.0], 90)
    assert flat == 0.0 and market_sigma(dates, growth) > 0.3


def test_matched_draws_use_only_the_errors_of_the_customers_own_group():
    from src.revenue_range import level_groups
    prob = np.ones(200)
    pred = np.r_[np.full(100, 4.0), np.full(100, 8.0)]
    errors = np.r_[np.full(50, 1.0), np.full(50, -1.0)]
    err_groups = np.r_[np.zeros(50, int), np.ones(50, int)]
    groups = level_groups(np.r_[np.full(50, 4.0), np.full(50, 8.0)], pred, 2)
    assert groups[:100].max() == 0 and groups[100:].min() == 1
    matched = simulate_totals(prob, pred, errors, n_sims=50, seed=1, error_groups=err_groups, customer_groups=groups)
    expected = 100 * np.expm1(4.0 + 1.0) + 100 * np.expm1(8.0 - 1.0)
    assert np.allclose(matched, expected)                                              # no randomness left: every error is the group's own
    pooled = simulate_totals(prob, pred, errors, n_sims=50, seed=1)
    assert pooled.std() > 0 and not np.allclose(pooled.mean(), expected, rtol=0.001)


def test_noise_correction_lowers_the_market_spread():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-01", periods=2160, freq="D")                       # 24 blocks of 90 days, a constant true level
    spend = rng.lognormal(6.5, 1.2, len(dates))
    assert market_sigma(dates, spend, correct_noise=True) < market_sigma(dates, spend)
