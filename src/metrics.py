"""Evaluation: scorers, cross-validation with out-of-fold predictions, the F1 threshold and the reports.

Cross-validation returns the validation score of *every* metric in the config per fold (plus the
train score and train-validation gap of the selection metric) and the out-of-fold predictions, so
one run reports everything side by side. The selection metric is the one tuning maximises and runs
are ranked by.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    get_scorer,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate


# --------------------------------------------------------------------------------------------------
# Scorers
# --------------------------------------------------------------------------------------------------

def _neg_rmse_eur(y_true_log, y_pred_log):
    """Negated RMSE in EUR, from log1p-scale targets/predictions (maximise)."""
    return -np.sqrt(mean_squared_error(np.expm1(y_true_log), np.expm1(y_pred_log)))


def _neg_mae_eur(y_true_log, y_pred_log):
    """Negated MAE in EUR, from log1p-scale targets/predictions (maximise)."""
    return -mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def _r2_eur(y_true_log, y_pred_log):
    """R² in EUR, from log1p-scale targets/predictions (maximise)."""
    return r2_score(np.expm1(y_true_log), np.expm1(y_pred_log))


# Regression scorers evaluated on the ORIGINAL EUR scale (the pipeline trains on log1p).
EUR_SCORERS = {
    "neg_rmse_eur": make_scorer(_neg_rmse_eur),
    "neg_mae_eur": make_scorer(_neg_mae_eur),
    "r2_eur": make_scorer(_r2_eur),
}

# The same scorers for models trained on the raw spend (no log target).
RAW_EUR_SCORERS = {
    "neg_rmse_eur": make_scorer(lambda t, p: -np.sqrt(mean_squared_error(t, p))),
    "neg_mae_eur": make_scorer(lambda t, p: -mean_absolute_error(t, p)),
    "r2_eur": make_scorer(r2_score),
}


def build_scorers(metrics: list, regression: bool = False, log_target: bool = True) -> dict:
    """{name: scorer}: scikit-learn names for classification, the EUR scorers for regression."""
    if regression:
        table = EUR_SCORERS if log_target else RAW_EUR_SCORERS
        return {m: table[m] for m in metrics}
    return {m: get_scorer(m) for m in metrics}


# --------------------------------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------------------------------

def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str,
                            regression: bool = False, n_jobs: int = 1):
    """Fit a fresh copy of `pipeline` on each fold's training part and score its validation part.

    Returns (fold_scores, oof):
      - fold_scores: one row per fold with the validation score of every metric, plus `train`,
        `validation` and `gap` (train - validation) of the selection metric;
      - oof: out-of-fold positive-class probabilities (classification) or predictions (regression),
        NaN for rows no fold validates (the expanding window never validates the first period).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, len(scores["fit_time"]) + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof = np.full(len(X), np.nan)
    for estimator, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        if regression:
            oof[val_idx] = estimator.predict(X.iloc[val_idx])
        else:
            oof[val_idx] = estimator.predict_proba(X.iloc[val_idx])[:, 1]
    return fold_scores, oof


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.

    Folds share most of their training rows, so their scores are correlated and the plain t-test is
    overconfident; the variance of the differences is inflated by `test_train_ratio` (validation rows /
    training rows per fold). Returns the mean difference (a - b), the folds a wins, t and the p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def validation_train_ratio(cv) -> float:
    """Mean (validation rows / training rows) over the folds, for the corrected paired t-test."""
    return float(np.mean([len(va) / len(tr) for tr, va in cv]))


# --------------------------------------------------------------------------------------------------
# Threshold and hold-out metrics
# --------------------------------------------------------------------------------------------------

def f1_threshold(y, prob) -> float:
    """Probability threshold that maximises F1 (NaN predictions are ignored)."""
    y, prob = np.asarray(y), np.asarray(prob)
    valid = ~np.isnan(prob)
    precision, recall, thresholds = precision_recall_curve(y[valid], prob[valid])
    # Where precision and recall are both 0, F1 is 0 (not 0/0 = NaN: np.argmax would return the NaN's position).
    denominator = precision + recall
    f1_curve = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.argmax(f1_curve[:-1])])


def fold_f1_at_threshold(y, oof, cv, threshold: float) -> np.ndarray:
    """F1 of every validation fold when its out-of-fold probabilities are cut at one `threshold`.

    The threshold is the F1-optimal one of the whole out-of-fold set (the one the deployed model uses),
    so these scores are what the model choice on F1 compares. Rows no fold validates are not scored.
    """
    y, oof = np.asarray(y), np.asarray(oof)
    folds = cv if isinstance(cv, list) else [(tr, va) for tr, va in cv.split(y)]
    return np.array([f1_score(y[va], (oof[va] >= threshold).astype(int)) for _, va in folds])


def rolling_thresholds(y, oof, cv) -> list:
    """For each fold k >= 2, the F1-optimal threshold of the out-of-fold probabilities of folds 1..k-1 only (never fold k or later)."""
    y, oof = np.asarray(y), np.asarray(oof)
    folds = cv if isinstance(cv, list) else list(cv.split(y))
    out = []
    for k in range(1, len(folds)):
        earlier = np.concatenate([va for _, va in folds[:k]])
        out.append(f1_threshold(y[earlier], oof[earlier]))
    return out


def rolling_fold_f1(y, oof, cv) -> np.ndarray:
    """A stricter CV F1, reported next to the normal one and NOT used for any choice: fold k (k >= 2) is cut at the threshold of the earlier folds
    (`rolling_thresholds`), so no threshold has seen the rows it is scored on. Fold 1 has no earlier fold and is skipped.

    The normal CV F1 (`fold_f1_at_threshold`) takes one threshold from all folds and scores it on those same folds: slightly optimistic.
    """
    y, oof = np.asarray(y), np.asarray(oof)
    folds = cv if isinstance(cv, list) else list(cv.split(y))
    return np.array([f1_score(y[va], (oof[va] >= t).astype(int)) for (_, va), t in zip(folds[1:], rolling_thresholds(y, oof, folds))])


def classification_metrics(y, prob, threshold: float) -> dict:
    """Hold-out scores of one fitted classifier at its threshold."""
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "f1": f1_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }


def regression_metrics(y_true, y_pred) -> dict:
    """RMSE, MAE and R² in EUR."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def customer_report(y, prob, threshold: float, customers, counts: pd.Series, top_n: int) -> dict:
    """ROC-AUC and F1 as usual, weighted by 1 / (rows of the customer), and without the top_n customers.

    `counts` maps customer_id -> number of rows, so each customer gets the same total weight in the
    weighted metrics; `top_n` removes the biggest customers from the unweighted comparison.
    """
    y, prob, customers = np.asarray(y), np.asarray(prob), pd.Series(np.asarray(customers))
    valid = ~np.isnan(prob)
    y, prob, customers = y[valid], prob[valid], customers[valid].reset_index(drop=True)
    pred = (prob >= threshold).astype(int)
    weights = 1.0 / customers.map(counts).to_numpy()
    rest = ~customers.isin(counts.nlargest(top_n).index).to_numpy()
    return {
        "roc_auc": roc_auc_score(y, prob),
        "roc_auc_weighted": roc_auc_score(y, prob, sample_weight=weights),
        f"roc_auc_no_top{top_n}": roc_auc_score(y[rest], prob[rest]),
        "f1": f1_score(y, pred),
        "f1_weighted": f1_score(y, pred, sample_weight=weights),
        f"f1_no_top{top_n}": f1_score(y[rest], pred[rest]),
    }


# --------------------------------------------------------------------------------------------------
# Text reports
# --------------------------------------------------------------------------------------------------

def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    return "\n".join([
        f"{title} ({len(fold_scores)} date-gap folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.4f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.4f}",
    ])


def oof_classification_report(y_true, oof, threshold: float) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    y_true, oof = np.asarray(y_true), np.asarray(oof)
    valid = ~np.isnan(oof)
    y_true, y_pred = y_true[valid], (oof[valid] >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                      index=["true 0", "true 1"], columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions ({valid.sum()} validated rows, threshold {threshold:.4f}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")
