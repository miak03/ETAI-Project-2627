"""The steps every script shares: set up a task, assess one model on it, and refit it for deployment.

    setup_classification / setup_regression -> everything the models need (X, y, folds, hold-out, ...)
    assess_classifier / assess_regressor     -> floor, untuned CV, tuning (+ nested CV), tuned CV,
                                                F1 threshold (classification), hold-out evaluation,
                                                report text and scoreboard row
    refit                                    -> the assessed pipeline refit on every training row

`assess` assesses one model, `compare` several, `train` assesses the chosen one and saves it.
"""
import shutil
import tempfile
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning

from src import bias_correction
from src.data import classification_xy, load_training_data, regression_xy, split_numeric_categorical
from src.metrics import (
    build_scorers,
    choose_threshold,
    f1_threshold,
    fold_f1_at_threshold,
    classification_metrics,
    cross_validate_pipeline,
    customer_report,
    cv_report,
    oof_classification_report,
    regression_metrics,
)
from src.model import MeanEnsemble, build_pipeline
from src.results import cleaning_report
from src.signal_check import detect_noise
from src.splits import describe_splits, make_splits
from src.tuning import nested_cross_validate, summarize_nested, tune_pipeline

# The Lasso / L1 voters of the feature selector may stop before full convergence on some folds;
# that only affects which features they vote for, so the warning is silenced (as in the original main.py).
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def find_model(models: list, name: str) -> dict:
    """The entry called `name` in a config list of models."""
    for model_cfg in models:
        if model_cfg["name"] == name:
            return model_cfg
    raise ValueError(f"No model named {name!r} in the config. Options: {[m['name'] for m in models]}")


def _cache():
    """A temporary folder for Pipeline(memory=...): reuses the fitted preprocessing/selection across trials."""
    return tempfile.mkdtemp(prefix="etai_cache_")


def _release_cache(pipeline, memory) -> None:
    """Switch the cache off on the returned pipeline and delete its folder (it was only for this assessment)."""
    if memory:
        pipeline.set_params(memory=None)
        shutil.rmtree(memory, ignore_errors=True)


def kept_features(pipeline) -> list:
    """Names of the features the fitted pipeline's model actually sees (for an ensemble: seen by any member)."""
    if isinstance(pipeline, MeanEnsemble):
        return list(dict.fromkeys(n for _, member in pipeline.members for n in kept_features(member)))
    names = pipeline.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    if "select" in pipeline.named_steps:
        names = [n for n, keep in zip(names, pipeline.named_steps["select"].get_support()) if keep]
    return names


# --------------------------------------------------------------------------------------------------
# Classification (repeat_purchase_90d)
# --------------------------------------------------------------------------------------------------

def setup_classification(config: dict, with_noise_scan: bool = False) -> dict:
    """Load + clean the training data and build X, y, the date-gap folds and the hold-out."""
    data, clean_stats = load_training_data(config)
    X, y, dates = classification_xy(data, config)
    cv, train_idx, holdout_idx = make_splits(config, dates)
    customer = config["data"]["customer_column"]
    numeric, categorical = split_numeric_categorical(X, [c for c in X.columns if c != customer])
    ctx = {
        "task": "classification", "config": config, "X": X, "y": y, "dates": dates, "cv": cv,
        "train_idx": train_idx, "holdout_idx": holdout_idx,
        "X_train": X.iloc[train_idx], "y_train": y.iloc[train_idx],
        "X_holdout": X.iloc[holdout_idx], "y_holdout": y.iloc[holdout_idx],
        "dates_train": dates.iloc[train_idx].reset_index(drop=True),
        "prep": {**config["preprocessing"], "numeric_features": numeric, "categorical_features": categorical},
        "weight_column": customer if config.get("training", {}).get("customer_weighting", False) else None,
        "counts": X[customer].value_counts(),
        "clean_stats": clean_stats,
    }
    ctx["header"] = _setup_text(ctx, data if with_noise_scan else None)
    return ctx


def _setup_text(ctx: dict, data_for_noise=None) -> str:
    """Cleaning, features and splits, the part of the report every model of a run shares."""
    config = ctx["config"]
    lines = ["--- Exploration & cleaning ---", cleaning_report(ctx["clean_stats"])]
    if data_for_noise is not None:
        noise = detect_noise(data_for_noise, config["data"])
        lines.append(f"noise features (MI p-value > 0.05): {noise.loc[noise.is_noise, 'feature'].tolist() or 'none'}")
    fe = config.get("feature_engineering", [])
    lines += ["", "--- Feature engineering ---",
              f"row-wise features ({len(fe)}): " + ", ".join(s["name"] for s in fe),
              "date features: purchase_dayofweek, purchase_month (sin/cos pairs when data.cyclical_dates)"]
    if isinstance(ctx["cv"], list):
        lines += ["", "--- Splits (date ranges and row counts) ---",
                  describe_splits(ctx["cv"], ctx["dates_train"]).to_string(index=False),
                  describe_splits([(ctx["train_idx"], ctx["holdout_idx"])], ctx["dates"], ["holdout"])
                  .to_string(index=False, header=False)]
    return "\n".join(lines)


def assess_classifier(ctx: dict, model_name: str, log=print) -> dict:
    """Assess one classifier on the training part, then evaluate it on the hold-out.

    Returns the tuned (unfitted) pipeline, its scores, threshold, report text and scoreboard row.
    """
    config, cv = ctx["config"], ctx["cv"]
    cv_cfg, tuning_cfg = config["cv"], config.get("tuning", {})
    selection_cfg = config.get("feature_selection", {})
    metrics, selection = cv_cfg["metrics"], cv_cfg["selection_metric"]
    scorers = build_scorers(metrics)
    model_cfg = find_model(config["models"], model_name)
    X_train, y_train = ctx["X_train"], ctx["y_train"]
    customer, top_n = config["data"]["customer_column"], config.get("evaluation", {}).get("top_customers", 10)
    memory = _cache() if tuning_cfg.get("cache", False) else None
    report = []

    # No-model floor on the same folds: always the most frequent class (F1 of "everyone returns").
    floor_scores, _ = cross_validate_pipeline(
        Pipeline([("model", DummyClassifier(strategy="most_frequent"))]), X_train, y_train, cv,
        scorers, selection)
    floor = floor_scores["validation"].mean()

    pipeline = build_pipeline(ctx["prep"], model_cfg, selection_cfg, customer_column=ctx["weight_column"],
                              memory=memory)
    untuned_scores, _ = cross_validate_pipeline(pipeline, X_train, y_train, cv, scorers, selection)
    untuned = untuned_scores["validation"].mean()
    log(f"  untuned CV {selection}: {untuned:.4f}   (no-model floor {floor:.4f})")
    report += [f"Model: {model_name} ({model_cfg['class']})  params: {model_cfg.get('params')}",
               f"No-model floor (most frequent class, same folds): {selection} {floor:.4f}"
               + (f" · f1 {floor_scores['f1'].mean():.4f}" if "f1" in metrics else ""),
               f"Untuned CV {selection}: {untuned:.4f} ± {untuned_scores['validation'].std():.4f}"]

    # Nested CV: honest estimate of "tune, then refit" (optional, slow; does not change the model).
    nested_cfg = config.get("nested_cv", {})
    search_space = tuning_cfg.get("search_spaces", {}).get(model_name)
    tuned = bool(tuning_cfg.get("enabled", False) and search_space)
    folds = None
    if tuned and nested_cfg.get("enabled", False) and isinstance(cv, list):
        folds = nested_cross_validate(
            pipeline, X_train, y_train, ctx["dates_train"], cv, metrics, selection, search_space,
            nested_cfg["n_trials"], tuning_cfg["random_state"], cv_cfg["n_splits"], cv_cfg.get("gap_days", 0),
            tuning_cfg.get("n_jobs", 1), nested_cfg.get("min_inner_train_rows", 300), model_name)
        summary = summarize_nested(folds, selection)
        log(f"  nested CV {selection}: {summary.outer_mean.iloc[0]:.4f} (optimism {summary.optimism.iloc[0]:+.4f})")
        report += ["", f"Nested CV ({nested_cfg['n_trials']} trials per outer fold)",
                   folds.drop(columns="model").to_string(index=False, float_format=lambda v: f"{v:.4f}"),
                   summary.to_string(index=False, float_format=lambda v: f"{v:.4f}")]

    best_params = {}
    if tuned:
        pipeline, study = tune_pipeline(pipeline, X_train, y_train, cv, selection, search_space,
                                        tuning_cfg["n_trials"], tuning_cfg["random_state"], tuning_cfg.get("n_jobs", 1))
        best_params = study.best_params
        log(f"  tuning CV {selection}: {study.best_value:.4f}  ({tuning_cfg['n_trials']} trials)")
        report += ["", f"Tuning ({tuning_cfg['n_trials']} Optuna trials): best {selection} {study.best_value:.4f}",
                   f"best params: {best_params}"]

    fold_scores, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, scorers, selection)
    log(f"  CV {selection}: {fold_scores['validation'].mean():.4f} ± {fold_scores['validation'].std():.4f}")
    report += ["", cv_report(fold_scores, metrics, selection, "Cross-validation (tuned)" if tuned else "Cross-validation")]

    # F1-optimal threshold from the out-of-fold predictions (all folds, or the most recent ones).
    thresholds = choose_threshold(y_train, oof, cv, config.get("threshold", {}))
    threshold = thresholds["used"]
    fold_f1 = fold_f1_at_threshold(y_train, oof, cv, threshold)      # CV F1 at the out-of-fold threshold
    report += ["", oof_classification_report(y_train, oof, threshold),
               f"CV F1 at this threshold, per fold: {np.round(fold_f1, 4).tolist()} "
               f"(mean {fold_f1.mean():.4f} ± {fold_f1.std():.4f})"]
    cust_oof = customer_report(y_train, oof, threshold, X_train[customer], ctx["counts"], top_n)

    # Hold-out: fit on the training part, score the latest period.
    pipeline.fit(X_train, y_train)
    _release_cache(pipeline, memory)
    kept = kept_features(pipeline)
    prob = pipeline.predict_proba(ctx["X_holdout"])[:, 1]
    holdout = classification_metrics(ctx["y_holdout"], prob, threshold)
    cust_holdout = customer_report(ctx["y_holdout"], prob, threshold, ctx["X_holdout"][customer], ctx["counts"], top_n)
    floor_holdout_f1 = classification_metrics(ctx["y_holdout"], np.ones(len(ctx["y_holdout"])), 0.5)["f1"]
    log(f"  CV f1 at the threshold {fold_f1.mean():.4f} ± {fold_f1.std():.4f}")
    log(f"  hold-out f1 {holdout['f1']:.4f} · roc_auc {holdout['roc_auc']:.4f}  (threshold {threshold:.4f})")

    report += ["", "--- Feature selection ---",
               f"kept {len(kept)} / {len(ctx['prep']['numeric_features']) + len(ctx['prep']['categorical_features'])}: "
               + ", ".join(kept),
               "", "--- Threshold: all out-of-fold predictions vs the last folds only ---"]
    for label, thr in thresholds.items():
        if label != "used":
            f1 = classification_metrics(ctx["y_holdout"], prob, thr)["f1"]
            report.append(f"  {label}: threshold {thr:.4f} -> hold-out F1 {f1:.4f}")
    report += [f"  used: {config.get('threshold', {}).get('method', 'all')}",
               "", "--- Hold-out evaluation (latest period) ---",
               *[f"  {m}: {v:.4f}" for m, v in holdout.items()],
               "", f"--- Customer view (weighted by 1 / rows-per-customer, and without the {top_n} biggest) ---",
               "  out-of-fold: " + str({m: round(v, 4) for m, v in cust_oof.items()}),
               "  hold-out:    " + str({m: round(v, 4) for m, v in cust_holdout.items()})]

    row = {"run": datetime.now().strftime("%Y%m%d_%H%M%S_") + model_name, "task": "classification",
           "model": model_name, "tuned": tuned, "feature_selection": _selection_text(pipeline),
           "customer_weighting": ctx["weight_column"] is not None, "metric": selection,
           "mean": fold_scores["validation"].mean(), "std": fold_scores["validation"].std(),
           "untuned": untuned, "floor": floor, "oof_f1": fold_scores["f1"].mean() if "f1" in metrics else np.nan,
           "cv_f1": fold_f1.mean(), "cv_f1_std": fold_f1.std(),
           "floor_f1": floor_scores["f1"].mean() if "f1" in metrics else np.nan, "floor_holdout_f1": floor_holdout_f1,
           "threshold": threshold, **{f"holdout_{m}": v for m, v in holdout.items()},
           "tuned_params": str(best_params),
           **{f"fold_{i}": s for i, s in enumerate(fold_scores["validation"], start=1)}}
    return {"name": model_name, "pipeline": pipeline, "fold_scores": fold_scores, "oof": oof,
            "threshold": threshold, "thresholds": thresholds, "fold_f1": fold_f1,
            "floor_f1_folds": floor_scores["f1"] if "f1" in metrics else None, "floor_holdout_f1": floor_holdout_f1, "holdout": holdout, "kept": kept,
            "best_params": best_params, "row": row, "nested_folds": folds, "report": "\n".join(report)}


def assess_ensemble(ctx: dict, log=print) -> dict:
    """Assess the mean of the `ensemble.members` (each tuned and assessed as `assess_classifier` does).

    Each member may override preprocessing settings (`ensemble.preprocessing`, e.g. ordinal encoding for the
    trees). The ensemble's out-of-fold and hold-out probabilities are the members' means; its threshold is the
    F1-optimal one of the out-of-fold probabilities, or of the out-of-fold and hold-out probabilities pooled
    (`ensemble.pool_holdout_threshold`; the hold-out is the period closest to the test set, see notebooks/metrics_and_threshold.ipynb). Returns the same
    keys as `assess_classifier`; the pipeline is a MeanEnsemble of the members fitted on the training part
    (`refit` refits it on every row).
    """
    config = ctx["config"]
    ens = config["ensemble"]
    y_train, y_hold, cv = ctx["y_train"].to_numpy(), ctx["y_holdout"].to_numpy(), ctx["cv"]
    members = []
    for name in ens["members"]:
        override = ens.get("preprocessing", {}).get(name) or {}
        log(f"--- assessing ensemble member {name}" + (f" (preprocessing {override})" if override else "") + " ---")
        members.append(assess_classifier({**ctx, "prep": {**ctx["prep"], **override}}, name, log=log))

    oof = np.mean([m["oof"] for m in members], axis=0)
    holdout_prob = np.mean([m["pipeline"].predict_proba(ctx["X_holdout"])[:, 1] for m in members], axis=0)
    thresholds = choose_threshold(ctx["y_train"], oof, cv, config.get("threshold", {}))
    valid = ~np.isnan(oof)
    thresholds["pooled with the hold-out"] = f1_threshold(np.r_[y_train[valid], y_hold], np.r_[oof[valid], holdout_prob])
    pooled = ens.get("pool_holdout_threshold", True)
    threshold = thresholds["pooled with the hold-out"] if pooled else thresholds["used"]
    thresholds["used"] = threshold
    fold_f1 = fold_f1_at_threshold(ctx["y_train"], oof, cv, threshold)
    fold_auc = np.array([roc_auc_score(y_train[va], oof[va]) for _, va in cv])
    holdout = classification_metrics(ctx["y_holdout"], holdout_prob, threshold)
    log(f"  ensemble ({len(members)} members): CV roc_auc {fold_auc.mean():.4f} ± {fold_auc.std():.4f} · "
        f"CV f1 {fold_f1.mean():.4f} ± {fold_f1.std():.4f} · hold-out f1 {holdout['f1']:.4f} · roc_auc {holdout['roc_auc']:.4f} "
        f"(threshold {threshold:.4f}, {'pooled with the hold-out' if pooled else 'out-of-fold only'})")

    lines = [f"{'=' * 70}", f"Ensemble: mean of {', '.join(ens['members'])}",
             "member preprocessing overrides: " + str(ens.get("preprocessing") or {}), "",
             f"{'':26s} {'CV ROC-AUC':>10s} {'CV F1':>8s} {'hold-out F1':>12s} {'hold-out AUC':>13s}"]
    for m in members:
        lines.append(f"{m['name']:26s} {m['row']['mean']:10.4f} {m['row']['cv_f1']:8.4f} {m['holdout']['f1']:12.4f} {m['holdout']['roc_auc']:13.4f}")
    lines += [f"{'ensemble (mean)':26s} {fold_auc.mean():10.4f} {fold_f1.mean():8.4f} {holdout['f1']:12.4f} {holdout['roc_auc']:13.4f}",
              "", "Thresholds: " + ", ".join(f"{k} {v:.4f}" for k, v in thresholds.items() if k != "used")
              + f"; used {threshold:.4f} ({'pooled' if pooled else 'out-of-fold'})",
              "(the members' F1 above is at their own thresholds; the ensemble's is at its own threshold)"]
    report = "\n\n".join(m["report"] for m in members) + "\n\n" + "\n".join(lines)

    row = {**members[0]["row"], "run": datetime.now().strftime("%Y%m%d_%H%M%S_") + "ensemble", "model": "ensemble",
           "tuned": all(m["row"]["tuned"] for m in members), "mean": fold_auc.mean(), "std": fold_auc.std(),
           "oof_f1": np.nan, "cv_f1": fold_f1.mean(), "cv_f1_std": fold_f1.std(), "threshold": threshold,
           **{f"holdout_{k}": v for k, v in holdout.items()},
           "tuned_params": str({m["name"]: m["best_params"] for m in members}),
           **{f"fold_{i}": s for i, s in enumerate(fold_auc, start=1)}}
    fold_scores = pd.DataFrame({"validation": fold_auc})
    pipeline = MeanEnsemble([(m["name"], m["pipeline"]) for m in members])
    return {"name": "ensemble", "pipeline": pipeline, "fold_scores": fold_scores, "oof": oof,
            "threshold": threshold, "thresholds": thresholds, "fold_f1": fold_f1,
            "floor_f1_folds": members[0]["floor_f1_folds"], "floor_holdout_f1": members[0]["floor_holdout_f1"],
            "holdout": holdout, "kept": kept_features(pipeline),
            "best_params": {m["name"]: m["best_params"] for m in members}, "row": row, "nested_folds": None,
            "members": [m["name"] for m in members], "report": report}


def _selection_text(pipeline) -> str:
    if "select" not in pipeline.named_steps:
        return "none"
    return f"vote(min_votes={pipeline.named_steps['select'].min_votes})"


# --------------------------------------------------------------------------------------------------
# Regression (spend_next_90d, returners only)
# --------------------------------------------------------------------------------------------------

def setup_regression(config: dict) -> dict:
    """Load + clean the training data, keep the returners with a spend, build X, y, folds and hold-out."""
    data, clean_stats = load_training_data(config)
    X, y, dates = regression_xy(data, config)
    reg_cfg = config["regression"]
    cv, train_idx, holdout_idx = make_splits(config, dates)
    numeric, categorical = split_numeric_categorical(X, list(X.columns))
    ctx = {
        "task": "regression", "config": config, "X": X, "y": y, "dates": dates, "cv": cv,
        "train_idx": train_idx, "holdout_idx": holdout_idx,
        "X_train": X.iloc[train_idx], "y_train": y.iloc[train_idx],
        "X_holdout": X.iloc[holdout_idx], "y_holdout": y.iloc[holdout_idx],
        "dates_train": dates.iloc[train_idx].reset_index(drop=True),
        "prep": {**config["preprocessing"], **reg_cfg.get("preprocessing", {}),
                 "numeric_features": numeric, "categorical_features": categorical},
        "clean_stats": clean_stats,
    }
    spend = y
    ctx["header"] = (_setup_text(ctx) + "\n\n--- Regression target ---\n"
                     f"training rows (returners with spend): {len(y)}\n"
                     f"spend: median {spend.median():.0f} · mean {spend.mean():.0f} · max {spend.max():.0f}\n"
                     f"log-target (log1p): {reg_cfg.get('log_target', True)}")
    return ctx


def assess_regressor(ctx: dict, model_name: str, log=print) -> dict:
    """Assess one regressor (EUR metrics) on the training part, then evaluate it on the hold-out returners."""
    config, cv = ctx["config"], ctx["cv"]
    reg_cfg = config["regression"]
    tuning_cfg, selection_cfg = reg_cfg.get("tuning", {}), reg_cfg.get("feature_selection", {})
    metrics, selection = reg_cfg["metrics"], reg_cfg["selection_metric"]
    model_cfg = find_model(reg_cfg["models"], model_name)
    # A model can opt out of the log target (log_target: false) and train on the raw EUR spend; its
    # scores are on the same EUR scale either way.
    log_target = model_cfg.get("log_target", reg_cfg.get("log_target", True))
    to_model = (lambda v: np.log1p(v)) if log_target else (lambda v: v)
    to_eur = (lambda v: np.expm1(v)) if log_target else (lambda v: v)
    y_fit = to_model(ctx["y_train"])
    scorers = build_scorers(metrics, regression=True, log_target=log_target)
    memory = _cache() if tuning_cfg.get("cache", False) else None
    report = [f"Model: {model_name} ({model_cfg['class']})  params: {model_cfg.get('params')}"
              + ("" if log_target else "  (raw spend, no log target)")]

    # No-model floor: always the median training spend (raw EUR), same folds.
    raw_scorers = build_scorers(metrics, regression=True, log_target=False)
    floor_scores, _ = cross_validate_pipeline(Pipeline([("model", DummyRegressor(strategy="median"))]),
                                              ctx["X_train"], ctx["y_train"], cv, raw_scorers, selection,
                                              regression=True)
    floor = floor_scores["validation"].mean()

    pipeline = build_pipeline(ctx["prep"], model_cfg, selection_cfg, target_type="continuous",
                              smearing=reg_cfg.get("smearing", False) and log_target, memory=memory)
    untuned_scores, _ = cross_validate_pipeline(pipeline, ctx["X_train"], y_fit, cv, scorers, selection,
                                                regression=True)
    untuned = untuned_scores["validation"].mean()
    log(f"  untuned CV {selection}: {untuned:.2f}   (median floor {floor:.2f})")
    report += [f"No-model floor (median spend, same folds): {selection} {floor:.2f}",
               f"Untuned CV {selection}: {untuned:.2f} ± {untuned_scores['validation'].std():.2f}"]

    search_space = tuning_cfg.get("search_spaces", {}).get(model_name)
    tuned = bool(tuning_cfg.get("enabled", False) and search_space)
    best_params = {}
    if tuned:
        pipeline, study = tune_pipeline(pipeline, ctx["X_train"], y_fit, cv, scorers[selection], search_space,
                                        tuning_cfg["n_trials"], tuning_cfg["random_state"], tuning_cfg.get("n_jobs", 1))
        best_params = study.best_params
        log(f"  tuning CV {selection}: {study.best_value:.2f}  ({tuning_cfg['n_trials']} trials)")
        report += ["", f"Tuning ({tuning_cfg['n_trials']} Optuna trials): best {selection} {study.best_value:.2f}",
                   f"best params: {best_params}"]

    fold_scores, oof = cross_validate_pipeline(pipeline, ctx["X_train"], y_fit, cv, scorers, selection, regression=True)
    uncorrected = fold_scores.copy()

    # Bias correction (regression.bias_correction): one factor from the out-of-fold predictions of the training part. Each CV fold
    # is scored with a factor estimated on the OTHER folds only; the final factor (stored in the bundle) uses all folds.
    method = reg_cfg.get("bias_correction", "none")
    y_eur = ctx["y_train"].to_numpy(dtype=float)
    factor = bias_correction.estimate_factor(method, y_eur, oof, log_target)
    if method != "none":
        corrected = bias_correction.fold_metrics(method, oof, y_eur, cv, metrics, log_target)
        for m in metrics:
            fold_scores[m] = corrected[m]
        fold_scores["validation"] = fold_scores[selection]
        log(f"  bias correction '{method}': factor {factor:.4f}; uncorrected CV {selection} "
            f"{uncorrected['validation'].mean():.2f} -> corrected {fold_scores['validation'].mean():.2f}")
        report += ["", f"Bias correction '{method}': factor {factor:.4f} (from the out-of-fold predictions); the fold scores below use a factor from the other folds"]
    log(f"  CV {selection}: {fold_scores['validation'].mean():.2f} ± {fold_scores['validation'].std():.2f}")
    report += ["", cv_report(fold_scores, metrics, selection, "Cross-validation (tuned)" if tuned else "Cross-validation")]

    pipeline.fit(ctx["X_train"], y_fit)
    _release_cache(pipeline, memory)
    kept = kept_features(pipeline)
    holdout = regression_metrics(ctx["y_holdout"], bias_correction.to_eur(pipeline.predict(ctx["X_holdout"]), method, factor, log_target))
    log(f"  hold-out RMSE {holdout['rmse']:.2f} · MAE {holdout['mae']:.2f} · R² {holdout['r2']:.4f}")
    report += ["", "--- Feature selection ---",
               f"kept {len(kept)} / {len(ctx['prep']['numeric_features']) + len(ctx['prep']['categorical_features'])}: "
               + ", ".join(kept),
               "", "--- Hold-out evaluation (latest returners, EUR) ---",
               *[f"  {m}: {v:.4f}" for m, v in holdout.items()]]

    row = {"run": datetime.now().strftime("%Y%m%d_%H%M%S_") + model_name, "task": "regression",
           "model": model_name, "tuned": tuned, "feature_selection": _selection_text(pipeline),
           "customer_weighting": False, "metric": selection,
           "mean": fold_scores["validation"].mean(), "std": fold_scores["validation"].std(),
           "untuned": untuned, "floor": floor, "oof_f1": np.nan, "threshold": np.nan,
           **{f"holdout_{m}": v for m, v in holdout.items()}, "tuned_params": str(best_params),
           **{f"fold_{i}": s for i, s in enumerate(fold_scores["validation"], start=1)}}
    return {"name": model_name, "pipeline": pipeline, "fold_scores": fold_scores, "holdout": holdout,
            "kept": kept, "log_target": log_target, "best_params": best_params, "row": row, "oof": oof,
            "bias_correction": method, "bias_factor": factor, "fold_scores_uncorrected": uncorrected,
            "report": "\n".join(report)}


# --------------------------------------------------------------------------------------------------
# Final model
# --------------------------------------------------------------------------------------------------

def refit(ctx: dict, result: dict):
    """Refit the assessed (tuned) pipeline on every training row, hold-out included."""
    pipeline = result["pipeline"]
    if ctx["task"] == "regression":
        y = np.log1p(ctx["y"]) if result["log_target"] else ctx["y"]
        return pipeline.fit(ctx["X"], y)
    return pipeline.fit(ctx["X"], ctx["y"])
