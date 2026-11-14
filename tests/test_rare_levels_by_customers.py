"""RareLevelsByCustomers counts distinct customers, not rows, and is fitted on the training part only.

Run with:  python -m tests.test_rare_levels_by_customers
"""
import numpy as np
import pandas as pd

from src.customer_features import RareLevelsByCustomers


def _train():
    # level "a": 3 customers (1 row each); "b": ONE customer with 5 rows; "c": 2 customers; one missing
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 4, 4, 4, 4, 5, 6, 7],
        "level": ["a", "a", "a", "b", "b", "b", "b", "b", "c", "c", None],
    })


def test_levels_are_counted_by_customers_not_rows():
    out = RareLevelsByCustomers(min_customers=3, columns=["level"]).fit(_train()).transform(_train())
    assert list(out.level[:3]) == ["a", "a", "a"]                    # 3 customers: kept
    assert set(out.level[3:8]) == {"other"}                          # 5 rows but 1 customer: grouped
    assert set(out.level[8:10]) == {"other"}                         # 2 customers: grouped
    assert pd.isna(out.level.iloc[10])                               # missing stays missing


def test_unseen_levels_and_other_columns():
    model = RareLevelsByCustomers(min_customers=3, columns=["level", "not_there"]).fit(_train())
    new = pd.DataFrame({"customer_id": [9, 9], "level": ["a", "zzz"], "x": [1.0, 2.0]})
    out = model.transform(new)
    assert list(out.level) == ["a", "other"]                         # unseen in training -> other
    assert list(out.x) == [1.0, 2.0]
    assert list(new.level) == ["a", "zzz"]                           # input untouched


def test_fitted_on_training_rows_only():
    model = RareLevelsByCustomers(min_customers=3, columns=["level"]).fit(_train())
    many = pd.DataFrame({"customer_id": range(100, 120), "level": ["c"] * 20})   # new rows do not change it
    assert set(model.transform(many).level) == {"other"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
