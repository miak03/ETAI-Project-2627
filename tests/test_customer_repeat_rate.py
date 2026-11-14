"""CustomerRepeatRate leakage tests.

Run with:  python -m tests.test_customer_repeat_rate   (also collected by pytest if it is installed)
"""
import numpy as np
import pandas as pd

from src.customer_features import CustomerRepeatRate

# One customer "A": purchases at day 0, 50, 100, 200 (labels 1, 0, 1, 0) and a second customer "B".
DAYS = [0, 50, 100, 200, 0, 300]
CUSTOMERS = ["A", "A", "A", "A", "B", "B"]
LABELS = [1, 0, 1, 0, 1, 1]


def _frame(days=DAYS, customers=CUSTOMERS):
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(days, unit="D")
    return pd.DataFrame({"customer_id": customers, "purchase_date": dates, "other": 1.0})


def _fit_transform(labels=LABELS, m=1.0):
    return CustomerRepeatRate(m=m).fit_transform(_frame(), pd.Series(labels))


def test_row_uses_only_labels_that_were_known_90_days_earlier():
    out = _fit_transform()
    g = np.mean(LABELS)                                  # 4/6
    # day 0 and day 50: nothing dated <= t - 90 days yet -> the overall rate, 0 known purchases
    assert list(out.known_purchases[:2]) == [0, 0]
    assert np.allclose(out.customer_repeat_rate[:2], g)
    # day 100: only the day-0 purchase (label 1) is resolved (day 50 is only 50 days old)
    assert out.known_purchases[2] == 1
    assert np.isclose(out.customer_repeat_rate[2], (1 + 1 * g) / (1 + 1))
    # day 200: day 0, 50 and 100 are resolved (labels 1, 0, 1)
    assert out.known_purchases[3] == 3
    assert np.isclose(out.customer_repeat_rate[3], (2 + 1 * g) / (3 + 1))


def test_own_label_never_changes_the_row():
    base = _fit_transform()
    for i in range(len(LABELS)):
        flipped = list(LABELS)
        flipped[i] = 1 - flipped[i]
        out = _fit_transform(flipped)
        # g changes with any flipped label, so compare the raw counts, not the shrunk rate
        assert out.known_purchases[i] == base.known_purchases[i]
        returns = out.customer_repeat_rate * (out.known_purchases + 1) - np.mean(flipped)
        base_returns = base.customer_repeat_rate * (base.known_purchases + 1) - np.mean(LABELS)
        assert np.isclose(returns[i], base_returns[i]), f"row {i} depends on its own label"


def test_label_younger_than_90_days_never_changes_the_row():
    base = _fit_transform()
    flipped = list(LABELS)
    flipped[1] = 1 - flipped[1]                          # day-50 label: 50 days old at day 100
    out = _fit_transform(flipped)
    returns = lambda o, y: o.customer_repeat_rate * (o.known_purchases + 1) - np.mean(y)
    assert np.isclose(returns(out, flipped)[2], returns(base, LABELS)[2])    # day 100 unaffected
    assert not np.isclose(returns(out, flipped)[3], returns(base, LABELS)[3])  # day 200 does use it


def test_exactly_90_days_old_counts():
    X = _frame(days=[0, 90], customers=["A", "A"])
    out = CustomerRepeatRate(m=1.0).fit_transform(X, pd.Series([1, 0]))
    assert list(out.known_purchases) == [0, 1]


def test_transform_only_looks_up_the_frozen_table():
    X_train = _frame()
    model = CustomerRepeatRate(m=1.0).fit(X_train, pd.Series(LABELS))
    g = np.mean(LABELS)
    new = pd.DataFrame({"customer_id": ["A", "B", "Z"],
                        "purchase_date": pd.to_datetime(["2021-01-01"] * 3), "other": 1.0})
    out = model.transform(new)
    assert list(out.known_purchases) == [4, 2, 0]                       # all training rows of A and B
    assert np.allclose(out.customer_repeat_rate, [(2 + g) / 5, (2 + g) / 3, g])   # unknown customer -> g
    # a row's value does not depend on the other rows being transformed
    alone = model.transform(new.iloc[[0]])
    assert np.isclose(alone.customer_repeat_rate.iloc[0], out.customer_repeat_rate.iloc[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
