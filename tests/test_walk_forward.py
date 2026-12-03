"""Walk-forward retraining: the gap rule, labels rebuilt from past purchases only, and no leakage into earlier windows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from src.walk_forward import predict_walk_forward, reconstruct_labels, training_mask, window_mask, windows

GAP = 98


def test_windows_cover_the_period_without_overlap():
    w = windows("2025-05-24", "2026-10-07", 1)
    assert w[0][0] == pd.Timestamp("2025-05-24") and w[1][0] == pd.Timestamp("2025-06-24") and w[-1][1] == pd.Timestamp("2026-10-07")
    assert all(a[1] == b[0] for a, b in zip(w, w[1:]))
    assert len(windows("2023-06-17", "2025-02-16", 3)) == 7


def test_training_mask_needs_gap_days_between_the_row_and_the_retrain_date():
    dates = pd.to_datetime(["2025-02-14 17:00", "2025-02-15 08:00", "2025-02-16 00:00", "2025-05-24 00:00"], format="%Y-%m-%d %H:%M")
    mask = training_mask(dates, "2025-05-24", GAP)
    assert mask.tolist() == [True, True, False, False]          # 2025-05-24 - 98 days = 2025-02-15 (by calendar day, ties count)
    assert window_mask(dates, "2025-02-15", "2025-02-16").tolist() == [False, True, False, False]


def _purchases(seed=0, customers=40):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(customers):
        t = pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 60)))
        while t < pd.Timestamp("2023-06-30"):
            rows.append({"customer_id": c, "date": t, "amount": float(rng.gamma(2.0, 200.0))})
            t += pd.Timedelta(days=int(rng.exponential(45)) + 1)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def _brute_force(p, i, as_of, horizon=90):
    row = p.iloc[i]
    if row.date + pd.Timedelta(days=horizon) >= as_of:
        return None
    later = p[(p.customer_id == row.customer_id) & (p.date > row.date) & (p.date <= row.date + pd.Timedelta(days=horizon)) & (p.date < as_of)]
    return (1.0 if len(later) else 0.0), (later.amount.sum() if len(later) else np.nan)


def test_reconstructed_labels_match_a_brute_force_rebuild_and_use_only_past_purchases():
    p = _purchases()
    as_of = pd.Timestamp("2022-09-15")
    labels = reconstruct_labels(p, as_of)
    for i in range(0, len(p), 17):
        expected = _brute_force(p, i, as_of)
        if expected is None:
            assert np.isnan(labels.label.iloc[i])
        else:
            assert labels.label.iloc[i] == expected[0]
            assert (np.isnan(labels.spend.iloc[i]) and np.isnan(expected[1])) or abs(labels.spend.iloc[i] - expected[1]) < 1e-9
    # purchases dated on or after as_of change nothing: dropping them, or rewriting them, gives the same labels for the shared rows
    future = p.date >= as_of
    dropped = reconstruct_labels(p[~future], as_of)
    changed = p.copy()
    changed.loc[future, "amount"] = 1e6
    changed.loc[future, "customer_id"] = 999
    rewritten = reconstruct_labels(changed, as_of)
    pd.testing.assert_frame_equal(labels[~future], dropped)
    pd.testing.assert_frame_equal(labels[~future], rewritten[~future])
    # the last 90 days before as_of have no label yet
    assert labels[(p.date + pd.Timedelta(days=90) >= as_of) & ~future].label.isna().all()


class _Spy(BaseEstimator, ClassifierMixin):
    """A logistic regression on f1/f2 that records the dates of the rows it is fitted on and predicts."""
    log = []

    def __init__(self):
        self.model = LogisticRegression()

    def fit(self, X, y):
        _Spy.log.append(("fit", pd.to_datetime(X["t"]).max(), len(X)))
        self.model.fit(X[["f1", "f2"]], y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        _Spy.log.append(("predict", pd.to_datetime(X["t"]).min(), len(X)))
        return self.model.predict_proba(X[["f1", "f2"]])


def _setup(p, perturb_from=None, seed=1):
    """train rows: purchases up to 2021-12-31 (real labels from all purchases); test rows: purchases from 2022-04-01."""
    rng = np.random.default_rng(seed)
    full = reconstruct_labels(p, pd.Timestamp("2030-01-01"))
    gap = p.groupby("customer_id").date.diff().dt.days.fillna(0)
    X = pd.DataFrame({"f1": rng.normal(size=len(p)), "f2": gap.to_numpy(), "t": p.date.to_numpy()})
    X["f1"] += (full.label.fillna(0).to_numpy() - 0.5) * 1.5                      # a feature that carries the label, so the model is not trivial
    train = (p.date <= "2021-12-31").to_numpy()
    test = (p.date >= "2022-04-01").to_numpy()
    purchases = pd.concat([p[train], p[test]], ignore_index=True)
    X_test = X[test].reset_index(drop=True)
    if perturb_from is not None:                                                    # rewrite everything dated on or after `perturb_from`
        late = (p[test].date >= perturb_from).to_numpy()
        X_test.loc[late, ["f1", "f2"]] = rng.normal(size=(late.sum(), 2)) * 5
        pl = (purchases.date >= perturb_from).to_numpy()
        purchases.loc[pl, "amount"] = 12345.0
        purchases.loc[pl & (np.arange(len(purchases)) % 2 == 0), "customer_id"] = 777
    return X[train].reset_index(drop=True), full.label[train].to_numpy(), full.spend[train].to_numpy(), p.date[train].to_numpy(), X_test, p.date[test].to_numpy(), purchases, int(train.sum())


def _run(p, perturb_from=None):
    _Spy.log = []
    Xtr, ytr, str_, dtr, Xte, dte, purchases, n_train = _setup(p, perturb_from)
    regressor = {"pipeline": Pipeline([("m", LinearRegression())]), "log_target": True}
    # the regressor sees the same columns; give it only the numeric features through a wrapper-free pipeline
    from sklearn.compose import ColumnTransformer
    regressor["pipeline"] = Pipeline([("c", ColumnTransformer([("keep", "passthrough", ["f1", "f2"])])), ("m", LinearRegression())])
    result = predict_walk_forward(Xtr, ytr, str_, dtr, Xte, dte, purchases, n_train, _Spy, regressor, 0.5, GAP, 1, log=lambda *a: None)
    return result, list(_Spy.log), Xte, dte


def test_no_row_is_predicted_by_a_model_that_used_a_purchase_from_its_window_or_later():
    p = _purchases()
    result, log, Xte, dte = _run(p)
    w = windows(pd.to_datetime(dte).min(), pd.to_datetime(dte).max() + pd.Timedelta(days=1), 1)
    fits = [e for e in log if e[0] == "fit"]
    predicts = [e for e in log if e[0] == "predict"]
    assert len(fits) == len(predicts) == len(w) and len(w) >= 6
    for (s, nxt), fit, predict in zip(w, fits, predicts):
        assert fit[1].normalize() <= s.normalize() - pd.Timedelta(days=GAP)          # every training row is at least 98 days older than the window start
        assert predict[1] >= s                                                      # the window's rows start at s
    assert (result.window_start.notna()).all() and (result.decision >= 0).all()
    # each prediction row sits in the window of the model that predicted it
    assert ((pd.to_datetime(dte) >= result.window_start) & (pd.to_datetime(dte) < result.window_start + pd.Timedelta(days=32))).all()
    # the training set of later windows grows (retraining uses the labels that became known), never shrinks
    assert result.groupby("window_start").train_rows.first().is_monotonic_increasing


def test_changing_everything_dated_from_a_month_on_never_changes_the_earlier_predictions():
    p = _purchases()
    base, _, _, dte = _run(p)
    cut = pd.Timestamp("2022-09-01")
    changed, _, _, _ = _run(p, perturb_from=cut)
    early = np.asarray(pd.to_datetime(dte) < cut)
    assert early.sum() > 20
    # rows predicted by a window that starts before `cut` are identical, whatever happened from `cut` on (features, purchases, labels)
    before = (base.window_start < cut).to_numpy() & early
    assert before.sum() > 20
    pd.testing.assert_frame_equal(base[before].reset_index(drop=True), changed[before].reset_index(drop=True))
    # sanity: the check can fail: rewriting purchases from the PREVIOUS window changes at least one later prediction
    later = (base.window_start >= cut + pd.Timedelta(days=150)).to_numpy()
    changed_early, _, _, _ = _run(p, perturb_from=pd.Timestamp("2022-04-01"))
    assert not np.allclose(base[later].probability, changed_early[later].probability)
