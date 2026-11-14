"""Train, tune and compare pipelines, evaluate the best on the test set, and write the
Kaggle submission. Run with:

    python main.py --task classification   # repeat_purchase_90d (default)
    python main.py --task regression       # spend_next_90d (returners only)
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import warnings

from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data import join_table, load_data, split_numeric_categorical
from src.evaluate import EUR_SCORERS, RAW_EUR_SCORERS, cross_validate_pipeline, customer_report
from src.features import add_date_features, add_features
from src.customer_features import CustomerRepeatRate
from src.model import build_pipeline
from src.preprocessing import clean_data, split_features_target
from src.results import save_comparison, save_model
from src.signal import detect_noise
from src.splits import date_gap_holdout, date_gap_splits, describe_splits
from src.tuning import nested_cross_validate, summarize_nested, tune_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def prepare_data(config: dict):
    """Load raw data, clean, join customer features, add date features, sort chronologically.

    Returns (data, clean_stats) where clean_stats counts what cleaning fixed on the raw data.
    """
    data_config = config["data"]
    data = load_data(data_config["path"])

    # Measured on the RAW data, before cleaning removes anything.
    target = data_config["target"]
    drop_cols = data_config.get("drop_columns", [])
    feat_cols = [c for c in data.columns if c not in {target, *drop_cols}]
    n_raw = len(data)
    n_blank = int(data[feat_cols].isna().all(axis=1).sum())
    neg_cols = data_config.get("non_negative_columns", [])
    neg_hits = {c: int((data[c] < 0).sum()) for c in neg_cols if (data[c] < 0).sum()}

    rule_stats = {}   # what every cleaning rule changed (duplicates, recomputed / filled / invalid values, ...)
    data = clean_data(data, data_config, stats=rule_stats)
    join_features = data_config.get("join_features", [])
    data = join_table(data, data_config.get("join_path"), data_config.get("join_key"), join_features)
    date_col = data_config.get("date_column")
    data = add_date_features(data, date_col)
    if date_col and date_col in data.columns:
        data = data.sort_values(date_col, key=pd.to_datetime)
    return data, {"n_raw": n_raw, "n_blank": n_blank, "neg_hits": neg_hits, **rule_stats}


def log_cleaning(clean_stats: dict, log) -> None:
    """Log what every cleaning rule changed, counted on the RAW training data (before cleaning)."""
    nonzero = lambda d: {k: v for k, v in d.items() if v} or "none"
    log(f"raw rows: {clean_stats['rows_in']}")
    log(f"exact duplicate rows dropped: {clean_stats['duplicate_rows']}")
    log(f"blank rows dropped: {clean_stats['blank_rows']}")
    log(f"rows after cleaning: {clean_stats['rows_in'] - clean_stats['duplicate_rows'] - clean_stats['blank_rows']}")
    log(f"values recomputed from the row (inconsistent): {nonzero(clean_stats['recomputed_values'])}")
    log(f"missing values filled from the row: {nonzero(clean_stats['filled_values'])}")
    log(f"invalid values set to missing (row constraints): {nonzero(clean_stats['invalid_values'])}")
    log(f"negative values set to missing: {nonzero(clean_stats['negative_values'])}")


def _customer_levels(prep_config: dict, customer_col: str) -> dict | None:
    """Settings for the by-customer rare-level grouping (preprocessing.min_level_customers), or None."""
    n = prep_config.get("min_level_customers")
    if not n:
        return None
    return {"min_customers": n, "columns": prep_config.get("min_level_customers_columns", []),
            "customer_column": customer_col}


def _f1_threshold(y, prob) -> float:
    """Probability threshold that maximises F1 (NaN predictions are ignored)."""
    valid = ~np.isnan(prob)
    precision, recall, thresholds = precision_recall_curve(y[valid], prob[valid])
    f1_curve = 2 * precision * recall / (precision + recall)
    return float(thresholds[np.argmax(f1_curve[:-1])])


def _split_and_cv(config: dict, dates: pd.Series):
    """Return (cv, train_idx, test_idx) for the config's temporal (date-gap) or stratified split."""
    cv_config = config["cv"]
    gap_days = cv_config.get("gap_days", 0)
    if cv_config.get("temporal", False):
        train_idx, test_idx = date_gap_holdout(dates, config["test_set"]["size"], gap_days)
        dates_train = dates.iloc[train_idx].reset_index(drop=True)
        cv = date_gap_splits(dates_train, cv_config["n_splits"], gap_days)
    else:
        idx = np.arange(len(dates))
        split = int(len(idx) * (1 - config["test_set"]["size"]))
        train_idx, test_idx = idx[:split], idx[split:]
        cv = StratifiedKFold(cv_config["n_splits"], shuffle=True, random_state=cv_config["random_state"])
    return cv, train_idx, test_idx


def _feature_specs(config: dict, task_config: dict | None = None) -> list:
    """Row-wise feature specs: feature_engineering + the history flags when they are enabled.

    history_flags.enabled is the default for both tasks; a task block (e.g. `regression`) can override it
    with its own `history_flags: {enabled: ...}`.
    """
    flags = {**config.get("history_flags", {}), **(task_config or {}).get("history_flags", {})}
    specs = list(config.get("feature_engineering", []))
    return specs + (flags.get("features", []) if flags.get("enabled", False) else [])


def _feature_columns(data: pd.DataFrame, data_config: dict, target: str, extra_drop: list) -> pd.DataFrame:
    """Split features/target using an overridden target + drop list."""
    cfg = {**data_config, "target": target, "drop_columns": extra_drop}
    return split_features_target(data, cfg)


def run_classification(config: dict, data: pd.DataFrame, clean_stats: dict):
    data_config = config["data"]

    report = []

    def log(msg: str = "") -> None:
        print(msg)
        report.append(msg)

    log("=" * 70)
    log("PIPELINE REPORT — ETAI-Project-2627 (Group 17) · classification")
    log("=" * 70)

    noise_df = detect_noise(data, data_config)
    noise_features = noise_df.loc[noise_df["is_noise"], "feature"].tolist()

    log("\n--- Exploration & cleaning ---")
    log_cleaning(clean_stats, log)
    log(f"noise features (MI p-value > 0.05): {noise_features or 'none'}")

    date_col = data_config.get("date_column")
    dates = pd.to_datetime(data[date_col]).reset_index(drop=True)  # aligned with X (same order)
    X, y = split_features_target(data, data_config)
    # Customer ids stay in X only for weighting/evaluation; the preprocessor never uses them as a feature.
    customer_col = data_config["customer_column"]
    X[customer_col] = data[customer_col].to_numpy()
    # Customer repeat rate (features.customer_repeat_rate): the pipeline needs the purchase date in X too,
    # like the customer id; neither is a feature.
    repeat_cfg = config.get("features", {}).get("customer_repeat_rate", {})
    repeat_rate = None
    if repeat_cfg.get("enabled", False):
        X[date_col] = data[date_col].to_numpy()
        repeat_rate = {"m": repeat_cfg["m"], "customer_column": customer_col, "date_column": date_col}

    fe_config = _feature_specs(config)
    X = add_features(X, fe_config).drop(columns=data_config.get("drop_after_features", []))

    log("\n--- Feature engineering ---")
    log(f"row-wise features ({len(fe_config)}): " + ", ".join(spec["name"] for spec in fe_config))
    log("date features: purchase_dayofweek, purchase_month")

    cv_config = config["cv"]
    gap_days = cv_config.get("gap_days", 0)

    # Hold out the latest purchases for the final (honest) evaluation; the gap_days before it are
    # dropped from the training side.
    train_idx, test_idx = date_gap_holdout(dates, config["test_set"]["size"], gap_days)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    dates_train = dates.iloc[train_idx].reset_index(drop=True)

    # Cross-validation used for model selection and tuning.
    metrics = cv_config["metrics"]
    selection = cv_config["selection_metric"]
    cv, train_idx, test_idx = _split_and_cv(config, dates)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    gap_days = cv_config.get("gap_days", 0)
    dates_train = dates.iloc[train_idx].reset_index(drop=True)
    if isinstance(cv, list):
        log("\n=== Splits (date ranges and row counts) ===")
        log(describe_splits(cv, dates_train).to_string(index=False))
        log(describe_splits([(train_idx, test_idx)], dates, ["holdout"]).to_string(index=False, header=False))

    # Auto-detect numeric vs categorical features by dtype (the customer id and date are not features).
    feature_columns = [c for c in X.columns if c not in (customer_col, date_col)]
    numeric_features, categorical_features = split_numeric_categorical(X, feature_columns)
    if repeat_rate:
        numeric_features = numeric_features + CustomerRepeatRate.OUTPUT
    customer_levels = _customer_levels(config["preprocessing"], customer_col)
    prep = {
        **config["preprocessing"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    selection_cfg = config.get("feature_selection", {})
    tuning_cfg = config.get("tuning", {})
    weight_column = customer_col if config.get("training", {}).get("customer_weighting", False) else None
    counts = X[customer_col].value_counts()  # rows per customer, used to weight the evaluation
    top_n = config.get("evaluation", {}).get("top_customers", 10)
    customer_scores = {}

    # Tune and cross-validate every model; keep the best by the selection metric.
    comparison, normal_cv = {}, {}
    tuning_params = {}
    customer_scores = {}
    best_name, best_pipeline, best_score = None, None, -1.0
    best_oof, best_y = None, None

    for model_cfg in config["models"]:
        name = model_cfg["name"]
        log(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg, customer_column=weight_column,
                                  repeat_rate=repeat_rate, customer_levels=customer_levels)

        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"], tuning_cfg.get("n_jobs", 1),
            )
            tuning_params[name] = study.best_params
            log(f"  tuning CV {selection}: {study.best_value:.4f}")

        fold_scores, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, {m: m for m in metrics})
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
        customer_scores[name] = customer_report(
            y_train.to_numpy(), oof, _f1_threshold(y_train.to_numpy(), oof),
            X_train[customer_col], counts, top_n,
        )
        mean = fold_scores[selection].mean()
        normal_cv[name] = mean
        log(f"  CV {selection}: {mean:.4f} ± {fold_scores[selection].std():.4f}")
        if mean > best_score:
            best_name, best_pipeline, best_score = name, pipeline, mean
            best_oof, best_y = oof, y_train

    comparison_df = pd.DataFrame(comparison).T
    log("\n=== Model comparison (CV on train, mean ± std) ===")
    log(comparison_df.to_string())

    output = config["output"]
    results_dir = Path(output["results_dir"])
    model_dir = Path(output["model_dir"])
    results_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    save_comparison(comparison_df, results_dir / "comparison.csv")
    customer_df = pd.DataFrame(customer_scores).T
    log(f"\n=== Out-of-fold scores: plain, customer-weighted, without the {top_n} biggest customers ===")
    log(customer_df.round(4).to_string())
    save_comparison(customer_df, results_dir / "comparison_customers.csv")

    # Optional nested CV: honest estimate of "tune, then refit" per model (does not affect the final model).
    nested_cfg = config.get("nested_cv", {})
    if nested_cfg.get("enabled", False) and cv_config.get("temporal", False):
        nested_folds = []
        for model_cfg in config["models"]:
            name = model_cfg["name"]
            if name not in nested_cfg["models"]:
                continue
            start = time.time()
            nested_folds.append(nested_cross_validate(
                build_pipeline(prep, model_cfg, selection_cfg, customer_column=weight_column,
                               repeat_rate=repeat_rate, customer_levels=customer_levels),  # same untuned pipeline
                X_train, y_train, dates_train, cv, metrics, selection, tuning_cfg["search_spaces"][name],
                nested_cfg["n_trials"], tuning_cfg["random_state"], cv_config["n_splits"], gap_days,
                tuning_cfg.get("n_jobs", 1), nested_cfg.get("min_inner_train_rows", 300), name,
            ))
            log(f"\n  nested CV {name}: {time.time() - start:.0f}s")
        nested_folds = pd.concat(nested_folds, ignore_index=True)
        nested_df = summarize_nested(nested_folds, selection, normal_cv)
        log(f"\n=== Nested CV ({selection}; outer = date-gap folds, inner tuning {nested_cfg['n_trials']} trials) ===")
        log(nested_df.round(4).to_string(index=False))
        reduced = nested_folds[nested_folds.inner_splits < cv_config["n_splits"]]
        if len(reduced):
            log("  outer folds with fewer inner splits than cv.n_splits (small training part):")
            log(reduced[["model", "outer_fold", "train_rows", "inner_splits"]].to_string(index=False))
        normal_order = list(nested_df.sort_values("rank_normal").model)
        nested_order = list(nested_df.model)
        log("  ranking (nested outer score): " + " > ".join(nested_order))
        log("  ranking (normal CV):          " + " > ".join(normal_order))
        log("  -> the ranking " + ("is the same." if nested_order == normal_order else "DIFFERS from the normal run."))
        nested_df.to_csv(results_dir / "nested_cv.csv", index=False)
        nested_folds.to_csv(results_dir / "nested_cv_folds.csv", index=False)

    # F1-optimal threshold from the best model's out-of-fold predictions.
    best_threshold = _f1_threshold(best_y.to_numpy(), best_oof)
    # Alternative: the threshold from the out-of-fold predictions of the last folds only (most recent
    # period). Both are logged with the hold-out F1 they would give; threshold.method picks the one used.
    threshold_cfg = config.get("threshold", {})
    recent_threshold = None
    if isinstance(cv, list):
        recent = np.concatenate([va for _, va in cv[-threshold_cfg.get("recent_folds", 2):]])
        recent_threshold = _f1_threshold(best_y.to_numpy()[recent], best_oof[recent])
        if threshold_cfg.get("method", "all") == "recent":
            best_threshold = recent_threshold

    log(f"\n=== Best model: {best_name} (threshold {best_threshold:.4f}) ===")
    best_pipeline.fit(X_train, y_train)

    log("\n--- Feature selection ---")
    if selection_cfg.get("enabled", False):
        support = best_pipeline.named_steps["select"].get_support()
        ordered = prep["numeric_features"] + prep["categorical_features"]
        kept = [name for name, s in zip(ordered, support) if s]
        log(f"method: VoteSelector (RF + GBM + L1-LR), min_votes={selection_cfg.get('min_votes', 2)}")
        log(f"kept {len(kept)} / {len(ordered)}: {', '.join(kept)}")
    else:
        log("feature selection: off")

    log("\n--- Tuning & best model ---")
    if tuning_cfg.get("enabled", False) and best_name in tuning_params:
        log(f"best params ({best_name}): {tuning_params[best_name]}")

    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= best_threshold).astype(int)

    test_metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "average_precision": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
    }
    if recent_threshold is not None:
        all_threshold = _f1_threshold(best_y.to_numpy(), best_oof)
        log("\n--- Threshold: all out-of-fold predictions vs the last folds only ---")
        for label, thr in [("all folds", all_threshold), (f"last {threshold_cfg.get('recent_folds', 2)} folds", recent_threshold)]:
            log(f"  {label}: threshold {thr:.4f} -> hold-out F1 {f1_score(y_test, (y_prob >= thr).astype(int)):.4f}"
                f" (balanced accuracy {balanced_accuracy_score(y_test, (y_prob >= thr).astype(int)):.4f})")
        log(f"  used: {threshold_cfg.get('method', 'all')}")
    log("\n--- Test evaluation (held-out, latest 20%) ---")
    for m, v in test_metrics.items():
        log(f"  {m}: {v:.4f}")
    holdout_customers = customer_report(y_test, y_prob, best_threshold, X_test[customer_col], counts, top_n)
    log("  customer view: " + str({m: round(v, 4) for m, v in holdout_customers.items()}))

    # Per-customer view: the row-level score hides that the model leans on frequent buyers.
    log("\n--- Customer view (weighted by 1 / rows-per-customer, and without the biggest customers) ---")
    for name, cs in customer_scores.items():
        log(f"  {name}: roc_auc {cs['roc_auc']:.4f} · weighted {cs['roc_auc_weighted']:.4f} · "
            f"no_top{top_n} {cs[f'roc_auc_no_top{top_n}']:.4f}")

    best_pipeline.fit(X, y)
    save_model(best_pipeline, model_dir / "best_model.joblib")

    test = load_data(data_config["test_path"])
    ids = test["ID"]
    test = clean_data(test, data_config, drop_blank_rows=False)
    test = join_table(test, data_config.get("join_path"), data_config.get("join_key"), data_config.get("join_features", []))
    test = add_date_features(test, data_config.get("date_column"))
    test = add_features(test, fe_config)
    test_prob = best_pipeline.predict_proba(test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    submission = pd.DataFrame({"ID": ids, "repeat_purchase_90d": test_pred})
    prefix = output.get("submission_prefix", "submission")
    existing = [
        int(m.group(1))
        for f in results_dir.glob(f"{prefix}_Version*.csv")
        if (m := re.search(r"_Version(\d+)", f.name))
    ]
    version = (max(existing) + 1) if existing else 1
    submission_path = results_dir / f"{prefix}_Version{version:02d}.csv"
    submission.to_csv(submission_path, index=False)
    log(f"\nSaved submission ({len(submission)} rows) to {submission_path}")

    (results_dir / "threshold.txt").write_text(f"{best_threshold:.6f}")
    (results_dir / "test_report.txt").write_text("\n".join(report))


def run_regression(config: dict, data: pd.DataFrame, clean_stats: dict):
    data_config = config["data"]
    reg_cfg = config["regression"]

    report = []

    def log(msg: str = "") -> None:
        print(msg)
        report.append(msg)

    log("=" * 70)
    log("REGRESSION REPORT — spend_next_90d (returners only)")
    log("=" * 70)

    returner = (data["repeat_purchase_90d"] == 1) & data["spend_next_90d"].notna()
    data_reg = data[returner].copy()

    log("\n--- Cleaning (same rules as the classification, counted on the raw training data) ---")
    log_cleaning(clean_stats, log)

    log("\n--- Regression target ---")
    log(f"training rows (returners with spend): {len(data_reg)}")
    spend = data_reg["spend_next_90d"]
    log(f"spend: median {spend.median():.0f} · mean {spend.mean():.0f} · max {spend.max():.0f}")
    log(f"log-target (log1p): {reg_cfg.get('log_target', True)}")

    # Features: everything except both targets and the columns the config drops (IDs, dates, decoys);
    # the same drop_columns / drop_after_features as the classification.
    reg_dates = pd.to_datetime(data_reg[data_config["date_column"]]).reset_index(drop=True)
    X, y = _feature_columns(
        data_reg, data_config, reg_cfg["target"],
        [*data_config.get("drop_columns", []), data_config["target"]],
    )
    fe_config = _feature_specs(config, reg_cfg)
    X = add_features(X, fe_config).drop(columns=data_config.get("drop_after_features", []))

    log_target = reg_cfg.get("log_target", True)
    y_model = np.log1p(y) if log_target else y

    cv_config = config["cv"]
    metrics = reg_cfg["metrics"]
    selection = reg_cfg["selection_metric"]
    cv, train_idx, test_idx = _split_and_cv(config, reg_dates)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_model.iloc[train_idx], y_model.iloc[test_idx]
    y_raw_train, y_raw_test = y.iloc[train_idx], y.iloc[test_idx]   # spend in EUR (for models without the log target)
    if isinstance(cv, list):
        dates_train = reg_dates.iloc[train_idx].reset_index(drop=True)
        log("\n=== Splits (date ranges and row counts) ===")
        log(describe_splits(cv, dates_train).to_string(index=False))
        log(describe_splits([(train_idx, test_idx)], reg_dates, ["holdout"]).to_string(index=False, header=False))

    numeric_features, categorical_features = split_numeric_categorical(X, list(X.columns))
    prep = {
        **config["preprocessing"],
        **reg_cfg.get("preprocessing", {}),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    # By-customer rare-level grouping needs the customer id in X (never a feature).
    customer_col = data_config["customer_column"]
    customer_levels = _customer_levels(prep, customer_col)
    if customer_levels:
        X[customer_col] = data_reg[customer_col].to_numpy()
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    selection_cfg = reg_cfg.get("feature_selection", {})
    tuning_cfg = reg_cfg.get("tuning", {})
    scorers = {m: EUR_SCORERS[m] for m in metrics}
    selection_scorer = scorers[selection]

    comparison = {}
    tuning_params = {}
    best_name, best_pipeline, best_score, best_log = None, None, -float("inf"), True
    smearing = reg_cfg.get("smearing", False)

    for model_cfg in reg_cfg["models"]:
        name = model_cfg["name"]
        # A model can opt out of the log target (log_target: false) and train on the raw EUR spend; its
        # scores are on the same EUR scale either way.
        model_log = model_cfg.get("log_target", log_target)
        y_fit = y_train if model_log else y_raw_train
        model_scorers = scorers if model_log else {m: RAW_EUR_SCORERS[m] for m in metrics}
        log(f"\n=== {name} ===" + ("" if model_log else " (raw spend, no log target)"))
        pipeline = build_pipeline(prep, model_cfg, selection_cfg, target_type="continuous",
                                  customer_levels=customer_levels, smearing=smearing and model_log)

        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_fit, cv, model_scorers[selection], search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"],
            )
            tuning_params[name] = study.best_params
            log(f"  tuning CV {selection}: {study.best_value:.4f}")

        fold_scores, oof = cross_validate_pipeline(
            pipeline, X_train, y_fit, cv, model_scorers, regression=True
        )
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
        mean = fold_scores[selection].mean()
        log(f"  CV {selection}: {mean:.4f} ± {fold_scores[selection].std():.4f}")
        if mean > best_score:
            best_name, best_pipeline, best_score, best_log = name, pipeline, mean, model_log

    # Reference: always predict the median spend (same folds, same hold-out). Not a candidate for "best".
    if reg_cfg.get("baseline", {}).get("enabled", False):
        dummy = Pipeline([("model", DummyRegressor(strategy="median"))])
        raw_scorers = {m: RAW_EUR_SCORERS[m] for m in metrics}
        dummy_scores, _ = cross_validate_pipeline(dummy, X_train, y_raw_train, cv, raw_scorers, regression=True)
        comparison["baseline_median"] = {
            m: f"{dummy_scores[m].mean():.4f} ± {dummy_scores[m].std():.4f}" for m in metrics
        }
        dummy_pred = dummy.fit(X_train, y_raw_train).predict(X_test)
        log("\n--- Baseline (always the median training spend, EUR) ---")
        log(f"  CV {selection}: {dummy_scores[selection].mean():.4f} ± {dummy_scores[selection].std():.4f}")
        log(f"  hold-out RMSE: {np.sqrt(mean_squared_error(y_raw_test, dummy_pred)):.2f}  "
            f"MAE: {mean_absolute_error(y_raw_test, dummy_pred):.2f}  R²: {r2_score(y_raw_test, dummy_pred):.4f}")

    comparison_df = pd.DataFrame(comparison).T
    log("\n=== Model comparison (CV on train, mean ± std) ===")
    log(comparison_df.to_string())

    output = reg_cfg.get("output", config["output"])
    results_dir = Path(output["results_dir"])
    model_dir = Path(output["model_dir"])
    results_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    save_comparison(comparison_df, results_dir / "comparison_regression.csv")

    log(f"\n=== Best regressor: {best_name} ===")
    best_pipeline.fit(X_train, y_train if best_log else y_raw_train)

    log("\n--- Feature selection ---")
    if selection_cfg.get("enabled", False):
        support = best_pipeline.named_steps["select"].get_support()
        ordered = prep["numeric_features"] + prep["categorical_features"]
        kept = [name for name, s in zip(ordered, support) if s]
        log(f"method: VoteSelector (RF + GBM + Lasso), min_votes={selection_cfg.get('min_votes', 2)}")
        log(f"kept {len(kept)} / {len(ordered)}: {', '.join(kept)}")
    else:
        log("feature selection: off")

    log("\n--- Tuning & best model ---")
    if tuning_cfg.get("enabled", False) and best_name in tuning_params:
        log(f"best params ({best_name}): {tuning_params[best_name]}")

    y_pred = best_pipeline.predict(X_test)
    y_pred = np.expm1(y_pred) if best_log else y_pred
    y_true = y_raw_test

    log("\n--- Test evaluation (held-out returners, EUR) ---")
    log(f"  RMSE: {np.sqrt(mean_squared_error(y_true, y_pred)):.2f}")
    log(f"  MAE: {mean_absolute_error(y_true, y_pred):.2f}")
    log(f"  R²: {r2_score(y_true, y_pred):.4f}")

    # Refit on all returners and save the model (coherence: applied only to returners).
    best_pipeline.fit(X, y_model if best_log else y)
    save_model(best_pipeline, model_dir / "best_regressor.joblib")
    log(f"\nSaved regression model to {model_dir / 'best_regressor.joblib'}")

    (results_dir / "regression_report.txt").write_text("\n".join(report))


def main():
    parser = argparse.ArgumentParser(description="Run the classification or regression pipeline.")
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification",
        help="which pipeline to run (default: classification)",
    )
    args = parser.parse_args()

    config = load_config()
    data, clean_stats = prepare_data(config)

    if args.task == "regression":
        run_regression(config, data, clean_stats)
    else:
        run_classification(config, data, clean_stats)


if __name__ == "__main__":
    main()
