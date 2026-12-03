"""Incentive segments: the rule, the value at risk, the summary."""
import pandas as pd

from src.incentive import LIKELY, LOW, VALUABLE, add_incentive_segments, segment_summary


def _frame():
    return pd.DataFrame({"customer": [1, 2, 3, 4, 5, 6], "calibrated_probability": [0.9, 0.2, 0.3, 0.1, 0.5, 0.45],
                         "calibrated_threshold": 0.4, "spend_if_returning": [1000.0, 900.0, 100.0, 800.0, 50.0, 700.0]})


def test_segments_follow_the_rule_and_value_at_risk_is_the_unlikely_share_of_the_spend():
    out = add_incentive_segments(_frame())
    assert out.value_at_risk.round(2).tolist() == [100.0, 720.0, 70.0, 720.0, 25.0, 385.0]
    seg = dict(zip(out.customer, out.segment))
    assert seg[1] == LIKELY and seg[5] == LIKELY and seg[6] == LIKELY                       # at or above the threshold (a probability equal to it counts)
    assert seg[2] == VALUABLE and seg[4] == VALUABLE                                        # below the threshold, spend in the top half (median 750)
    assert seg[3] == LOW


def test_summary_has_the_three_segments_and_adds_up():
    out = add_incentive_segments(_frame())
    summary = segment_summary(out)
    assert summary.segment.tolist() == [LIKELY, VALUABLE, LOW]
    assert summary.customers.sum() == len(out) and abs(summary.share.sum() - 1) < 1e-12
    assert abs(summary.total_value_at_risk.sum() - out.value_at_risk.sum()) < 1e-9
