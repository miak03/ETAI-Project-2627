"""Rows without a purchase date: blank ones go with the blank rows, a row with features but no date is dropped and counted; the test set keeps every row."""
import numpy as np
import pandas as pd

from src.preprocessing import clean_data

CFG = {"date_column": "purchase_date", "target": "repeat_purchase_90d", "id_column": "ID", "drop_duplicates": True,
       "drop_columns": ["ID", "customer_id", "purchase_date"]}


def _frame():
    return pd.DataFrame({
        "ID": [1, 2, 3, 4, 5], "customer_id": [10, 10, 11, 11, 12], "x": [1.0, 2.0, 3.0, np.nan, 5.0],
        "purchase_date": ["2020-01-01", "2020-02-01", None, None, "2020-03-01"], "repeat_purchase_90d": [1, 0, 1, 0, 1]})


def test_training_rows_without_a_date_are_dropped_and_counted():
    stats = {}
    out = clean_data(_frame(), CFG, stats=stats)
    assert list(out["ID"]) == [1, 2, 5]
    assert stats["missing_date_raw"] == 2
    assert stats["blank_rows"] == 1                # ID 4: no feature at all (only an ID, a customer, a label)
    assert stats["no_date_rows"] == 1              # ID 3 has a feature but no date: dropped, not guessed


def test_scoring_rows_are_never_dropped():
    stats = {}
    out = clean_data(_frame(), CFG, drop_blank_rows=False, stats=stats)
    assert len(out) == 5 and stats["no_date_rows"] == 0
