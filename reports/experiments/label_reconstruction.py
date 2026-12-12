"""Walk-forward step 1: can repeat_purchase_90d and spend_next_90d be rebuilt from the purchases in the files alone?

    python reports/experiments/label_reconstruction.py

For every row of train.csv: label = 1 if the same customer has a LATER purchase within 90 days; spend = the sum of a purchase-amount column over the
customer's purchases in the next 90 days. Only rows whose 90-day window ends before the last date in the file can be checked.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
AMOUNTS = ["Total a Pagar", "Total Liquido", "Total Bruto"]


def next_window(df: pd.DataFrame, days: int = 90, strict_day: bool = True, include_same_day: bool = False, amount: str | None = None) -> pd.DataFrame:
    """Per row: number of later purchases of the customer within `days` days, and the sum of `amount` over them."""
    d = df.copy()
    d["_t"] = d["purchase_date"].dt.normalize() if strict_day else d["purchase_date"]
    d = d.sort_values(["customer_id", "_t"], kind="stable")
    counts, sums = np.zeros(len(d)), np.zeros(len(d))
    pos = {idx: i for i, idx in enumerate(d.index)}
    for _, g in d.groupby("customer_id"):
        t = g["_t"].to_numpy("datetime64[ns]")
        a = g[amount].fillna(0).to_numpy() if amount else np.zeros(len(g))
        lo = np.searchsorted(t, t, side="left" if include_same_day else "right")          # first later purchase (same-day ones optional)
        hi = np.searchsorted(t, t + np.timedelta64(days, "D"), side="right")
        cum = np.r_[0, np.cumsum(a)]
        for k, idx in enumerate(g.index):
            counts[pos[idx]] = max(hi[k] - lo[k], 0) if not include_same_day else max(hi[k] - lo[k] - 1, 0)
            sums[pos[idx]] = cum[hi[k]] - cum[lo[k]] if not include_same_day else cum[hi[k]] - cum[lo[k]] - a[k]
    out = pd.DataFrame({"n_next": counts, "sum_next": sums}, index=d.index)
    return out.reindex(df.index)


def main():
    raw = pd.read_csv(ROOT / "data/Project_data/train.csv")
    raw["purchase_date"] = pd.to_datetime(raw["purchase_date"])
    last = raw["purchase_date"].max()
    print(f"train.csv: {len(raw)} rows, dates {raw.purchase_date.min():%Y-%m-%d} to {last:%Y-%m-%d}; {raw.duplicated(subset=[c for c in raw.columns if c != 'ID']).sum()} exact duplicate rows (apart from the ID)")
    for name, df in (("raw rows", raw), ("duplicates dropped", raw.drop_duplicates(subset=[c for c in raw.columns if c != "ID"]))):
        complete = df["purchase_date"] + pd.Timedelta(days=90) < last
        print(f"\n=== {name}: {len(df)} rows; {int(complete.sum())} with a 90-day window that ends before {last:%Y-%m-%d} ===")
        for label, kw in (("later date (strictly after the purchase day), <= 90 days", dict(strict_day=True)),
                          ("later timestamp (a purchase later the same day counts), <= 90 days", dict(strict_day=False)),
                          ("later date or the same day, <= 90 days", dict(strict_day=True, include_same_day=True))):
            w = next_window(df, **kw)
            rec = (w["n_next"] > 0).astype(int)[complete]
            y = df["repeat_purchase_90d"][complete]
            tab = pd.crosstab(y.rename("real"), rec.rename("rebuilt"))
            agree = (rec == y).mean()
            print(f"\n{label}\n  agreement {agree:.2%} ({int((rec == y).sum())} of {len(y)})\n" + tab.to_string())
    # ---- spend
    df = raw.drop_duplicates(subset=[c for c in raw.columns if c != "ID"])
    complete = df["purchase_date"] + pd.Timedelta(days=90) < last
    print("\n=== spend_next_90d: which amount column, summed over the later purchases within 90 days, reproduces it? (returners with a known spend, complete windows) ===")
    known = complete & df["spend_next_90d"].notna()
    print(f"{int(known.sum())} rows; spend_next_90d missing for {int((complete & df['repeat_purchase_90d'].eq(1) & df['spend_next_90d'].isna()).sum())} returners with a complete window")
    for amount in AMOUNTS:
        w = next_window(df, amount=amount)
        diff = (w["sum_next"] - df["spend_next_90d"])[known]
        print(f"  {amount:14s} exact (|diff| < 0.005): {(diff.abs() < 0.005).mean():.2%}   within 1 EUR: {(diff.abs() <= 1).mean():.2%}   median |diff| {diff.abs().median():.2f}   mean ratio rebuilt/real {(w['sum_next'][known] / df['spend_next_90d'][known]).mean():.3f}")
    # ---- completeness of the history in the files
    te = pd.read_csv(ROOT / "data/Project_data/test.csv")
    te["purchase_date"] = pd.to_datetime(te["purchase_date"])
    both = pd.concat([df.assign(src="train"), te.assign(src="test")], ignore_index=True).sort_values(["customer_id", "purchase_date", "ID"], kind="stable")
    both["prev_gap"] = both.groupby("customer_id")["purchase_date"].diff().dt.total_seconds() / 86400
    print("\n=== completeness of the purchase history in the files (train + test together) ===")
    for src in ("test", "train"):
        s = both[(both.src == src) & both.days_since_previous_purchase.notna()]
        has_prev = s.prev_gap.notna()
        match = (s.prev_gap.round() == s.days_since_previous_purchase.round()) & has_prev
        within1 = ((s.prev_gap - s.days_since_previous_purchase).abs() <= 1) & has_prev
        print(f"  {src}: {len(s)} rows with a known days_since_previous_purchase; a previous purchase exists in the files for {has_prev.mean():.1%}; "
              f"gap equals days_since_previous_purchase (rounded) for {match.mean():.1%} of them (within 1 day {within1.mean():.1%}); "
              f"among rows WITH a previous purchase in the files: {match[has_prev].mean():.1%}")
    s = both[both.src == "test"]
    count_in_files = both.groupby("customer_id").cumcount()
    print(f"  test rows: purchases before the row visible in the files vs prior_purchase_count: equal for {(count_in_files[s.index] == s.prior_purchase_count).mean():.1%}; "
          f"visible >= recorded for {(count_in_files[s.index] >= s.prior_purchase_count).mean():.1%}; the median recorded count is {s.prior_purchase_count.median():.0f}, visible {count_in_files[s.index].median():.0f}")


if __name__ == "__main__":
    main()
