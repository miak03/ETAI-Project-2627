"""Hyperparameter tuning with Optuna."""
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score

from src.splits import date_gap_splits


def tune_pipeline(pipeline, X, y, cv, scoring: str, search_space: dict, n_trials: int, random_state: int,
                  n_jobs: int = 1):
    """TPE search over a param spec; returns (best_pipeline, study). n_jobs parallelises the CV folds."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def _inner_splits(dates, y, n_splits: int, gap_days: int, min_train_rows: int):
    """Date-gap folds on the outer-training rows; use fewer splits if a fold would be too small.

    A fold is usable if its training part has at least min_train_rows rows and both classes, and its
    validation part has both classes. Returns (splits, n_used); ([], 0) if not even one split works.
    """
    for k in range(n_splits, 0, -1):
        splits = date_gap_splits(dates, k, gap_days)
        if all(len(tr) >= min_train_rows and len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2
               for tr, va in splits):
            return splits, k
    return [], 0


def nested_cross_validate(pipeline, X, y, dates, outer_cv, metrics: list, selection: str, search_space: dict,
                          n_trials: int, random_state: int, n_inner_splits: int, gap_days: int,
                          n_jobs: int = 1, min_train_rows: int = 300, name: str = "model") -> pd.DataFrame:
    """Honest estimate of "tune with Optuna, then refit": one row per outer date-gap fold.

    For every outer fold the inner date-gap folds are built from the outer-training rows only, the
    pipeline is tuned on them (tune_pipeline), refit on the outer-training rows and scored on the
    outer-validation rows. `dates` is aligned with X; outer_cv is a list of (train_idx, valid_idx).
    If no inner split is usable the outer fold is scored with the untuned pipeline (inner_splits = 0).
    """
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(outer_cv, 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[valid_idx], y.iloc[valid_idx]
        d_tr = dates.iloc[train_idx].reset_index(drop=True)

        inner_cv, n_used = _inner_splits(d_tr, y_tr.to_numpy(), n_inner_splits, gap_days, min_train_rows)
        if inner_cv:
            best, study = tune_pipeline(pipeline, X_tr, y_tr, inner_cv, selection, search_space,
                                        n_trials, random_state, n_jobs)
            inner_best, params = study.best_value, study.best_params
        else:
            best, inner_best, params = clone(pipeline), np.nan, {}
        best.fit(X_tr, y_tr)

        row = {
            "model": name, "outer_fold": fold,
            "train_rows": len(train_idx), "train_from": d_tr.min().date(), "train_to": d_tr.max().date(),
            "valid_rows": len(valid_idx), "valid_from": dates.iloc[valid_idx].min().date(),
            "valid_to": dates.iloc[valid_idx].max().date(),
            "inner_splits": n_used, "inner_best": inner_best,
        }
        row.update({m: get_scorer(m)(best, X_va, y_va) for m in metrics})
        row["params"] = str(params)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_nested(folds: pd.DataFrame, selection: str, normal_cv: dict | None = None) -> pd.DataFrame:
    """Per model: outer score mean/std, inner best mean, optimism (inner - outer) and ranking.

    Inner mean and optimism use only the outer folds that were tuned (inner_splits > 0); the optimism
    compares them with the outer score of those same folds. normal_cv optionally adds the normal CV
    score (name -> mean) and its rank among the same models.
    """
    rows = []
    for name, group in folds.groupby("model", sort=False):
        tuned = group[group.inner_splits > 0]
        rows.append({
            "model": name,
            "outer_mean": group[selection].mean(), "outer_std": group[selection].std(),
            "inner_mean": tuned.inner_best.mean(),
            "optimism": tuned.inner_best.mean() - tuned[selection].mean() if len(tuned) else np.nan,
            "tuned_folds": f"{len(tuned)}/{len(group)}",
        })
    table = pd.DataFrame(rows)
    table["rank_outer"] = table.outer_mean.rank(ascending=False).astype(int)
    if normal_cv:
        table["normal_cv"] = table.model.map(normal_cv)
        table["rank_normal"] = table.normal_cv.rank(ascending=False).astype(int)
    return table.sort_values("rank_outer").reset_index(drop=True)
