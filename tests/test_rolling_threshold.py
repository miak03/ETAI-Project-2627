"""The stricter CV F1: the threshold that scores fold k comes only from the folds before k."""
import numpy as np

from src.metrics import f1_threshold, rolling_fold_f1, rolling_thresholds
from src.selection import select_model


def _data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    oof = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    cv = [(np.arange(0, 100 * k), np.arange(100 * k, 100 * (k + 1))) for k in range(1, 6)]
    oof[:100] = np.nan                      # the first rows are never validated, as in the date-gap folds
    return y, oof, cv


def test_the_threshold_for_fold_k_never_uses_fold_k_or_later():
    y, oof, cv = _data()
    base = rolling_thresholds(y, oof, cv)
    assert len(base) == len(cv) - 1
    for k in range(1, len(cv)):
        later = np.concatenate([va for _, va in cv[k:]])
        y2, oof2 = y.copy(), oof.copy()
        y2[later], oof2[later] = 1 - y2[later], np.random.default_rng(k).random(len(later))      # rewrite fold k and everything after it
        assert rolling_thresholds(y2, oof2, cv)[:k] == base[:k]
        earlier = np.concatenate([va for _, va in cv[:k]])
        assert base[k - 1] == f1_threshold(y[earlier], oof[earlier])


def test_rolling_f1_scores_folds_two_onwards_and_does_not_change_the_choice():
    y, oof, cv = _data()
    rolling = rolling_fold_f1(y, oof, cv)
    assert len(rolling) == len(cv) - 1 and ((rolling >= 0) & (rolling <= 1)).all()
    result = lambda name, f1: {"name": name, "fold_f1": np.full(5, f1), "fold_scores": {"validation": np.full(5, 0.8)}}
    plain = [result("a", 0.70), result("b", 0.75)]
    with_rolling = [{**result("a", 0.70), "fold_f1_rolling": np.full(4, 0.99)}, {**result("b", 0.75), "fold_f1_rolling": np.full(4, 0.10)}]
    cfg = {"metric": "f1", "rule": "best"}
    chosen = select_model(with_rolling, cfg, "classification", "f1")
    assert chosen["name"] == select_model(plain, cfg, "classification", "f1")["name"] == "b"
    assert "CV F1 rolling" in chosen["text"]
