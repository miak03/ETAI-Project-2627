"""Ranked list for action: value at risk and three plain segments for the scored customers (dashboard, README).

The ranking says who to look at first; the model does not estimate the effect of an intervention.

value at risk = (1 - calibrated probability of returning) x predicted spend if the customer returns
  "Likely to return"      calibrated probability >= the calibrated decision threshold (the model says "returns")
  "At risk and valuable"  below the threshold and a predicted spend if returning in the top half of the scored customers
  "At risk, low value"    below the threshold and a predicted spend in the bottom half
"""
import numpy as np
import pandas as pd

LIKELY, VALUABLE, LOW = "Likely to return", "At risk and valuable", "At risk, low value"


def add_incentive_segments(df: pd.DataFrame, probability: str = "calibrated_probability", threshold: str = "calibrated_threshold",
                           spend: str = "spend_if_returning") -> pd.DataFrame:
    """Adds value_at_risk and segment. The 'top half' is the median predicted spend of all rows given (ties count as top half)."""
    out = df.copy()
    out["value_at_risk"] = (1.0 - out[probability]) * out[spend]
    median = out[spend].median()
    returns = out[probability] >= out[threshold]
    out["segment"] = np.where(returns, LIKELY, np.where(out[spend] >= median, VALUABLE, LOW))
    return out


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Customers, share, and total / mean value at risk per segment (always the three segments, in a fixed order)."""
    rows = []
    for name in (LIKELY, VALUABLE, LOW):
        part = df[df["segment"] == name]
        rows.append({"segment": name, "customers": int(len(part)), "share": len(part) / len(df) if len(df) else 0.0,
                     "total_value_at_risk": float(part["value_at_risk"].sum()), "mean_value_at_risk": float(part["value_at_risk"].mean()) if len(part) else 0.0})
    return pd.DataFrame(rows)
