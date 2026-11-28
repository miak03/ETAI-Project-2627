"""The four-case split of the expected-spend error must account for every customer and every euro of error."""
import numpy as np

from src.expected_spend import CASES, error_metrics, four_case_split


def _toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    returned = rng.random(n) < 0.6
    decided = np.where(rng.random(n) < 0.8, returned, ~returned)           # a classifier that is right 80% of the time
    real = np.where(returned, rng.gamma(2.0, 900.0, n), 0.0)
    pred = np.where(decided, rng.gamma(2.0, 800.0, n), 0.0)                # version 1: spend if "returns", else 0
    return returned, decided, real, pred


def test_cases_account_for_every_customer_and_every_euro():
    returned, decided, real, pred = _toy()
    split = four_case_split(returned, decided, real, pred)
    assert list(split.case) == CASES
    assert split.customers.sum() == len(real)
    assert abs(split.total_abs_error.sum() - np.abs(pred - real).sum()) < 1e-6
    assert abs(split.share_of_squared_error.sum() - 1.0) < 1e-9
    metrics = error_metrics(real, pred)
    assert abs(split.total_abs_error.sum() / len(real) - metrics["mae"]) < 1e-9


def test_each_case_has_the_expected_error_shape():
    returned, decided, real, pred = _toy()
    split = four_case_split(returned, decided, real, pred).set_index("case")
    assert split.loc["correct 'no'", "total_abs_error"] == 0.0                                  # predicted 0, real 0
    false_alarm = ~returned & decided
    assert abs(split.loc["false alarm", "total_abs_error"] - pred[false_alarm].sum()) < 1e-6    # error = the predicted spend
    missed = returned & ~decided
    assert abs(split.loc["missed customer", "total_abs_error"] - real[missed].sum()) < 1e-6     # error = the real spend
