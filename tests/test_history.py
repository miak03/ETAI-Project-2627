"""The purchase history shown by the client and the dashboard: summary numbers, filters, new-customer rules, similar-group fallback."""
import numpy as np
import pandas as pd

from src.history import (customer_history, describe, history_lines, is_high_volume, select_purchases, settings, similar_first_buyers,
                         summarize)

CFG = {"high_volume_first_purchase_quantile": 0.90, "min_similar_group": 30, "default_last_n": 10}


def _table():
    return pd.DataFrame({
        "ID": [1, 2, 3, 4, 5], "customer_id": [7, 7, 7, 8, 7],
        "date": pd.to_datetime(["2020-01-01", "2020-01-11", "2021-03-01", "2020-06-01", "2022-01-01"]),
        "gross": [100.0, 200.0, 300.0, 50.0, 400.0], "discount": [10.0, np.nan, 30.0, 0.0, 5.0],
        "payment_type": ["card", "cash", "card", "card", "cash"], "region": ["R1"] * 5})


def _firsts(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"gross": rng.gamma(2.0, 400.0, n), "region": rng.choice(["R1", "R2"], n, p=[0.9, 0.1]),
                         "returned": rng.integers(0, 2, n), "spend": rng.gamma(2.0, 500.0, n)})


def test_summary_of_a_small_customer():
    history = customer_history(_table(), 7, before=pd.Timestamp("2021-12-31"))
    assert list(history["ID"]) == [1, 2, 3]                                   # the 2022 purchase and customer 8 are not in it
    s = summarize(history)
    assert s["purchases"] == 3 and s["total_gross"] == 600.0 and s["total_discount"] == 40.0     # a missing discount adds nothing
    assert s["mean_gap_days"] == (10 + 415) / 2                              # 2020-01-01 -> 01-11 -> 2021-03-01 (2020 is a leap year)
    assert s["first"] == pd.Timestamp("2020-01-01") and s["last"] == pd.Timestamp("2021-03-01")


def test_history_excludes_the_purchase_itself_and_later_ones():
    history = customer_history(_table(), 7, before=pd.Timestamp("2021-03-01"), exclude_id=3)
    assert list(history["ID"]) == [1, 2]


def test_since_filter_and_last_n():
    history = customer_history(_table(), 7)
    assert list(select_purchases(history, since_year=2021)["ID"]) == [3, 5]
    assert list(select_purchases(history, last_n=2)["ID"]) == [3, 5]
    assert list(select_purchases(history, last_n=1, since_year=2020)["ID"]) == [5]
    assert len(select_purchases(history)) == 4
    assert list(select_purchases(history, start="2020-01-05", end="2021-03-01")["ID"]) == [2, 3]      # custom range, end day included


def test_known_customer_gets_summary_and_purchase_list():
    purchase = {"ID": 99, "customer_id": 7, "date": pd.Timestamp("2022-06-01"), "gross": 10.0, "prior_purchase_count": 4}
    desc = describe(_table(), _firsts(), purchase, CFG)
    assert desc["kind"] == "known" and desc["summary"]["purchases"] == 4
    text = "\n".join(history_lines(desc, last_n=2))
    assert "4 purchases on file" in text and "2021-03-01" in text and "2020-01-01" not in text.split("Purchases")[1]


def test_new_customer_below_the_quantile_gets_one_line():
    firsts = _firsts()
    purchase = {"ID": 99, "customer_id": 1234, "date": pd.Timestamp("2022-06-01"), "gross": float(firsts.gross.median()), "region": "R1", "prior_purchase_count": 0}
    desc = describe(_table(), firsts, purchase, CFG)
    assert desc["kind"] == "new" and not desc["high_volume"]
    assert history_lines(desc) == ["First purchase, no history."]


def test_high_volume_new_customer_gets_the_extra_block():
    firsts = _firsts()
    big = float(firsts.gross.quantile(0.95))
    assert is_high_volume(firsts, big, 0.90) and not is_high_volume(firsts, float(firsts.gross.median()), 0.90)
    purchase = {"ID": 99, "customer_id": 1234, "date": pd.Timestamp("2022-06-01"), "gross": big, "discount": 12.0,
                "payment_type": "card", "region": "R1", "prior_purchase_count": 0}
    lines = history_lines(describe(_table(), firsts, purchase, CFG), reason_lines=["1. a reason"])
    text = "\n".join(lines)
    assert lines[0].startswith("First purchase, no history.") and "HIGH-VOLUME" in text
    assert "payment card" in text and "region R1" in text and "returned within 90 days" in text and "1. a reason" in text


def test_similar_group_falls_back_when_too_small():
    firsts = _firsts(400)
    big = float(firsts.gross.quantile(0.95))
    # region R2 is rare, so (R2, top quartile) has far fewer than 30 customers -> the quartile group
    small = similar_first_buyers(firsts, "R2", big, min_group=30)
    assert small["fell_back"] and small["group"].startswith("all first-time buyers in the same amount quartile") and small["size"] >= 30
    # a big region has enough customers: no fallback
    ok = similar_first_buyers(firsts, "R1", big, min_group=30)
    assert not ok["fell_back"] and ok["group"].startswith("first-time buyers in the same region") and ok["size"] >= 30
    # a threshold above every group size ends at all first-time buyers; an unknown region skips the region group
    assert similar_first_buyers(firsts, "R1", big, min_group=10_000)["group"] == "all first-time buyers"
    assert similar_first_buyers(firsts, None, big, min_group=30)["group"].startswith("all first-time buyers in the same amount quartile")
    group = firsts[(firsts.region == "R1") & (np.searchsorted(firsts.gross.quantile([.25, .5, .75]).to_numpy(), firsts.gross, side="right") == 3)]
    assert ok["size"] == len(group) and abs(ok["returned_pct"] - group.returned.mean() * 100) < 1e-9


def test_settings_defaults():
    assert settings({})["min_similar_group"] == 30 and settings({"history": {"min_similar_group": 5}})["min_similar_group"] == 5
