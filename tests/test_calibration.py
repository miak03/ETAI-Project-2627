"""Calibrators keep the ranking and lower the Brier score of a miscalibrated probability."""
import numpy as np
import pytest

from src.calibration import ProbabilityCalibrator, calibration_scores, crossfit_calibrated, reliability_table


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    return p, (rng.random(n) < p ** 2).astype(int)       # the true rate is p squared: the scores are too high


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_lowers_brier_and_is_monotone(method):
    p, y = _data()
    calibrator = ProbabilityCalibrator(method).fit(p[:3000], y[:3000])
    out = calibrator.predict(p[3000:])
    assert calibration_scores(y[3000:], out)["brier"] < calibration_scores(y[3000:], p[3000:])["brier"]
    order = np.argsort(p[3000:])
    assert np.all(np.diff(out[order]) >= -1e-12)


def test_crossfit_leaves_first_fold_and_unvalidated_rows_empty():
    p, y = _data(1000)
    cv = [(np.arange(0, 200), np.arange(200, 400)), (np.arange(0, 400), np.arange(400, 600)), (np.arange(0, 600), np.arange(600, 800))]
    oof = np.full(1000, np.nan)
    for _, va in cv:
        oof[va] = p[va]
    out = crossfit_calibrated(oof, y, cv, "sigmoid")
    assert np.isnan(out[:400]).all() and np.isnan(out[800:]).all() and not np.isnan(out[400:800]).any()


def test_reliability_table_counts_every_row():
    p, y = _data(500)
    table = reliability_table(y, p, 10)
    assert table.n.sum() == 500 and len(table) == 10


def test_calibrated_threshold_matches_the_raw_decision_even_inside_a_flat_step():
    """Isotonic maps ranges of raw probabilities to one value; the displayed comparison must still equal the decision."""
    from src.calibration import calibrated_threshold
    p, y = _data(3000)
    calibrator = ProbabilityCalibrator("isotonic").fit(p, y)
    plain = calibrator.model_.predict_proba(p.reshape(-1, 1))[:, 1]
    assert len(np.unique(plain)) < len(np.unique(p)) / 5          # really a step function
    for threshold in (0.3, float(np.sort(p)[1500]), 0.8):          # incl. a threshold taken from the middle of a step
        bundle = {"threshold": threshold, "calibrator": calibrator}
        cal, cthr = calibrator.predict(p), calibrated_threshold(bundle)
        assert ((cal >= cthr) == (p >= threshold)).all()
    assert calibrated_threshold({"threshold": 0.5}) == 0.5          # no calibrator: the raw threshold
