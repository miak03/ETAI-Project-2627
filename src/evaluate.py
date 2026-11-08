"""Evaluate a fitted pipeline with cross-validation."""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate


def cross_validate_pipeline(pipeline, X, y, cv, metrics: list):
    """Return per-fold test scores and out-of-fold positive-class probabilities."""
    scores = cross_validate(
        pipeline, X, y, cv=cv, scoring={m: m for m in metrics},
        return_train_score=True, return_estimator=True, return_indices=True,
    )
    fold_scores = pd.DataFrame({m: scores[f"test_{m}"] for m in metrics})
    fold_scores["fold"] = range(1, len(fold_scores) + 1)

    y_oof = np.full(len(X), np.nan)
    for estimator, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        y_oof[val_idx] = estimator.predict_proba(X.iloc[val_idx])[:, 1]
    return fold_scores, y_oof
