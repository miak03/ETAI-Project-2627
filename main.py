"""Train, tune and compare the models, then save the best one for prediction (see predict.py).

    python main.py                          # train if needed, then predict (deploy)
    python main.py --task classification    # train only the classifier (experiments)
    python main.py --task regression        # train only the regressor (experiments)

The default run trains the classifier and regressor when the saved models are missing, then
calls `predict.py` to score the batch data. `python predict.py` alone only predicts and errors
if the models are not saved yet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import warnings

from sklearn.exceptions import ConvergenceWarning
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
from src.evaluate import EUR_SCORERS, cross_validate_pipeline, customer_report
from src.features import add_date_features, add_features
from src.model import build_pipeline
from src.preprocessing import clean_data, split_features_target
from src.results import save_comparison, save_model
from src.signal import detect_noise
from src.splits import date_gap_holdout, date_gap_splits
from src.tuning import tune_pipeline

from src.predict import models_ready, predict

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

    data = clean_data(data, data_config)
    join_features = data_config.get("join_features", [])
    data = join_table(data, data_config.get("join_path"), data_config.get("join_key"), join_features)
    date_col = data_config.get("date_column")
    data = add_date_features(data, date_col)
    if date_col and date_col in data.columns:
        data = data.sort_values(date_col, key=pd.to_datetime)
    return data, {"n_raw": n_raw, "n_blank": n_blank, "neg_hits": neg_hits}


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


def run_classification(config: dict, data: pd.DataFrame, clean_stats: dict):
    """Train, tune and compare the classifiers, then save the best one with its threshold.

    For every model in `config["models"]`: build the pipeline, tune it (Optuna) on the
    date-gap folds, cross-validate it, and keep the one with the best CV selection metric. The
    winner is refit on all training rows, saved to `models/best_model.joblib`, and its
    F1-optimal probability threshold is written to `results/threshold.txt` for the deploy step.
    """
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
    log(f"rows (raw): {clean_stats['n_raw']}")
    log(f"blank rows dropped: {clean_stats['n_blank']}")
    log(f"negative values nulled: {clean_stats['neg_hits'] or 'none'}")
    log(f"noise features (MI p-value > 0.05): {noise_features or 'none'}")

    dates = pd.to_datetime(data[data_config["date_column"]]).reset_index(drop=True)
    X, y = split_features_target(data, data_config)
    customer_col = data_config["customer_column"]
    X[customer_col] = data[customer_col].to_numpy()  # kept only for the per-customer evaluation

    fe_config = config.get("feature_engineering", [])
    X = add_features(X, fe_config).drop(columns=data_config.get("drop_after_features", []))

    log("\n--- Feature engineering ---")
    log(f"row-wise features ({len(fe_config)}): " + ", ".join(spec["name"] for spec in fe_config))
    log("date features: purchase_dayofweek, purchase_month")

    cv_config = config["cv"]
    metrics = cv_config["metrics"]
    selection = cv_config["selection_metric"]
    cv, train_idx, test_idx = _split_and_cv(config, dates)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    feature_columns = [c for c in X.columns if c != customer_col]
    numeric_features, categorical_features = split_numeric_categorical(X, feature_columns)
    prep = {
        **config["preprocessing"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    selection_cfg = config.get("feature_selection", {})
    tuning_cfg = config.get("tuning", {})
    counts = X[customer_col].value_counts()
    top_n = config.get("evaluation", {}).get("top_customers", 10)

    comparison = {}
    tuning_params = {}
    customer_scores = {}
    best_name, best_pipeline, best_score = None, None, -1.0
    best_oof, best_y = None, None

    for model_cfg in config["models"]:
        name = model_cfg["name"]
        log(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg)

        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"],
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

    best_threshold = _f1_threshold(best_y.to_numpy(), best_oof)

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
    log("\n--- Test evaluation (held-out, latest 20%) ---")
    for m, v in test_metrics.items():
        log(f"  {m}: {v:.4f}")

    # Per-customer view: the row-level score hides that the model leans on frequent buyers.
    log("\n--- Customer view (weighted by 1 / rows-per-customer, and without the biggest customers) ---")
    for name, cs in customer_scores.items():
        log(f"  {name}: roc_auc {cs['roc_auc']:.4f} · weighted {cs['roc_auc_weighted']:.4f} · "
            f"no_top{top_n} {cs[f'roc_auc_no_top{top_n}']:.4f}")

    best_pipeline.fit(X, y)
    save_model(best_pipeline, model_dir / "best_model.joblib")

    (results_dir / "threshold.txt").write_text(f"{best_threshold:.6f}")
    (results_dir / "test_report.txt").write_text("\n".join(report))


def run_regression(config: dict, data: pd.DataFrame):
    """Train, tune and compare the regressors on the returners only, then save the best.

    `spend_next_90d` is only observed for customers who actually returned, so the regressor is
    trained on `log1p(spend)` of those rows (see `regression.log_target`). The winner is refit
    and saved to `models/best_regressor.joblib` for the deploy step.
    """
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

    log("\n--- Regression target ---")
    log(f"training rows (returners with spend): {len(data_reg)}")
    spend = data_reg["spend_next_90d"]
    log(f"spend: median {spend.median():.0f} · mean {spend.mean():.0f} · max {spend.max():.0f}")
    log(f"log-target (log1p): {reg_cfg.get('log_target', True)}")

    reg_dates = pd.to_datetime(data_reg[data_config["date_column"]]).reset_index(drop=True)
    X, y = split_features_target(
        data_reg, {**data_config, "target": reg_cfg["target"],
                   "drop_columns": ["ID", "customer_id", "repeat_purchase_90d", "purchase_date"]},
    )
    fe_config = config.get("feature_engineering", [])
    X = add_features(X, fe_config).drop(columns=data_config.get("drop_after_features", []))

    log_target = reg_cfg.get("log_target", True)
    y_model = np.log1p(y) if log_target else y

    cv_config = config["cv"]
    metrics = reg_cfg["metrics"]
    selection = reg_cfg["selection_metric"]
    cv, train_idx, test_idx = _split_and_cv(config, reg_dates)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_model.iloc[train_idx], y_model.iloc[test_idx]

    numeric_features, categorical_features = split_numeric_categorical(X, list(X.columns))
    prep = {
        **config["preprocessing"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    selection_cfg = reg_cfg.get("feature_selection", {})
    tuning_cfg = reg_cfg.get("tuning", {})
    scorers = {m: EUR_SCORERS[m] for m in metrics}
    selection_scorer = scorers[selection]

    comparison = {}
    tuning_params = {}
    best_name, best_pipeline, best_score = None, None, -float("inf")

    for model_cfg in reg_cfg["models"]:
        name = model_cfg["name"]
        log(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg, target_type="continuous")

        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection_scorer, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"],
            )
            tuning_params[name] = study.best_params
            log(f"  tuning CV {selection}: {study.best_value:.4f}")

        fold_scores, oof = cross_validate_pipeline(
            pipeline, X_train, y_train, cv, scorers, regression=True
        )
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
        mean = fold_scores[selection].mean()
        log(f"  CV {selection}: {mean:.4f} ± {fold_scores[selection].std():.4f}")
        if mean > best_score:
            best_name, best_pipeline, best_score = name, pipeline, mean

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
    best_pipeline.fit(X_train, y_train)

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
    y_pred = np.expm1(y_pred) if log_target else y_pred
    y_true = np.expm1(y_test) if log_target else y_test

    log("\n--- Test evaluation (held-out returners, EUR) ---")
    log(f"  RMSE: {np.sqrt(mean_squared_error(y_true, y_pred)):.2f}")
    log(f"  MAE: {mean_absolute_error(y_true, y_pred):.2f}")
    log(f"  R²: {r2_score(y_true, y_pred):.4f}")

    best_pipeline.fit(X, y_model)
    save_model(best_pipeline, model_dir / "best_regressor.joblib")
    log(f"\nSaved regression model to {model_dir / 'best_regressor.joblib'}")

    (results_dir / "regression_report.txt").write_text("\n".join(report))


def main():
    parser = argparse.ArgumentParser(
        description="Deploy the trained models on the batch data (train first if the models are missing)."
    )
    parser.add_argument(
        "--task", choices=["classification", "regression"], default=None,
        help="train only this task (default: deploy — predict, training first if needed)",
    )
    args = parser.parse_args()

    config = load_config()

    # Explicit training of a single task (experiments); no prediction.
    if args.task:
        data, clean_stats = prepare_data(config)
        if args.task == "regression":
            run_regression(config, data)
        else:
            run_classification(config, data, clean_stats)
        return

    # Default: deploy. Train both models first if they are not on disk yet.
    if not models_ready(config):
        print("No trained models found — running the training pipeline first.")
        data, clean_stats = prepare_data(config)
        run_classification(config, data, clean_stats)
        run_regression(config, data)

    predict(config)


if __name__ == "__main__":
    main()
