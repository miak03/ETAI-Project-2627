"""Evaluate a fitted pipeline with cross-validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate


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


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, regression: bool = False):
    """Return per-fold test scores and out-of-fold predictions.

    `scorers` is a {name: scorer-or-string} mapping. For classification
    (`regression=False`) the out-of-fold values are positive-class probabilities; for
    regression they are the raw predictions.
    """
    scores = cross_validate(
        pipeline, X, y, cv=cv, scoring=scorers,
        return_train_score=True, return_estimator=True, return_indices=True,
    )
    fold_scores = pd.DataFrame({m: scores[f"test_{m}"] for m in scorers})
    fold_scores["fold"] = range(1, len(fold_scores) + 1)

    y_oof = np.full(len(X), np.nan)
    for estimator, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        if regression:
            y_oof[val_idx] = estimator.predict(X.iloc[val_idx])
        else:
            y_oof[val_idx] = estimator.predict_proba(X.iloc[val_idx])[:, 1]
    return fold_scores, y_oof


def f1_optimal_threshold(y, prob) -> float:
    """Probability threshold that maximises F1 (NaN predictions are ignored)."""
    valid = ~np.isnan(prob)
    precision, recall, thresholds = precision_recall_curve(y[valid], prob[valid])
    f1_curve = 2 * precision * recall / (precision + recall)
    return float(thresholds[np.argmax(f1_curve[:-1])])


def customer_report(y, prob, threshold: float, customers, counts: pd.Series, top_n: int) -> dict:
    """ROC-AUC and F1 as usual, weighted by 1 / (rows of the customer), and without the top_n customers."""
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
