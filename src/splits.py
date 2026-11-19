"""Date-based splits with a gap between training and validation (leak-safe for 90-day labels)."""
import numpy as np
import pandas as pd


def _train_before(dates: pd.Series, cut, gap_days: int) -> np.ndarray:
    """Positions of purchases that happened before `cut` minus the gap."""
    return np.where(dates < cut - pd.Timedelta(days=gap_days))[0]


def date_gap_splits(dates, n_splits: int, gap_days: int):
    """Expanding-window folds: train on purchases before (cut - gap_days), validate after the cut.

    `dates` is aligned with X (same order). The cut dates are the date quantiles at
    i / (n_splits + 1), so folds hold similar row counts. With gap_days=0 this matches
    TimeSeriesSplit. Returns a list of (train_idx, valid_idx) positional index arrays.
    """
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    order = dates.sort_values().reset_index(drop=True)
    cuts = [order.iloc[int(len(order) * i / (n_splits + 1))] for i in range(1, n_splits + 1)]
    ends = cuts[1:] + [dates.max() + pd.Timedelta(days=1)]
    return [
        (_train_before(dates, cut, gap_days), np.where((dates >= cut) & (dates < end))[0])
        for cut, end in zip(cuts, ends)
    ]


def date_gap_holdout(dates, test_size: float, gap_days: int):
    """Latest `test_size` share of rows (by date) is the test set; train stops gap_days before it."""
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    cut = dates.sort_values().iloc[int(len(dates) * (1 - test_size))]
    return _train_before(dates, cut, gap_days), np.where(dates >= cut)[0]


def describe_splits(splits, dates, names=None) -> pd.DataFrame:
    """Date range and row counts of every (train, valid) split."""
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    rows = []
    for i, (tr, va) in enumerate(splits):
        rows.append({
            "split": names[i] if names else f"fold {i + 1}",
            "train_from": dates.iloc[tr].min().date(), "train_to": dates.iloc[tr].max().date(),
            "train_rows": len(tr),
            "valid_from": dates.iloc[va].min().date(), "valid_to": dates.iloc[va].max().date(),
            "valid_rows": len(va),
            "gap_days": (dates.iloc[va].min() - dates.iloc[tr].max()).days,
        })
    return pd.DataFrame(rows)


def make_splits(config: dict, dates):
    """(cv, train_idx, holdout_idx) from the config.

    Temporal (cv.temporal: true): the latest test_set.size share of rows is the hold-out, the
    gap_days before it are dropped from the training side, and the training part gets n_splits
    expanding-window date-gap folds. Otherwise: the last rows are the hold-out and the folds are
    stratified (only for comparison; the Kaggle test is later in time).
    """
    from sklearn.model_selection import StratifiedKFold

    cv_config, size = config["cv"], config["test_set"]["size"]
    if cv_config.get("temporal", False):
        gap_days = cv_config.get("gap_days", 0)
        train_idx, holdout_idx = date_gap_holdout(dates, size, gap_days)
        dates_train = pd.Series(pd.to_datetime(dates)).iloc[train_idx].reset_index(drop=True)
        return date_gap_splits(dates_train, cv_config["n_splits"], gap_days), train_idx, holdout_idx
    idx = np.arange(len(dates))
    split = int(len(idx) * (1 - size))
    cv = StratifiedKFold(cv_config["n_splits"], shuffle=True, random_state=config["test_set"]["random_state"])
    return cv, idx[:split], idx[split:]
