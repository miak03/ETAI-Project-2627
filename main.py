"""Train, tune and compare classification pipelines, evaluate the best on the test set,
and write the Kaggle submission."""
import re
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
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

from src.data import join_table, load_data, split_numeric_categorical
from src.evaluate import cross_validate_pipeline
from src.features import add_date_features, add_features
from src.model import build_pipeline
from src.preprocessing import clean_data, split_features_target, split_train_test
from src.results import save_comparison, save_model
from src.signal import detect_noise
from src.tuning import tune_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    data_config = config["data"]

    # Everything logged below (printed AND kept) ends up in results/test_report.txt.
    report = []

    def log(msg: str = "") -> None:
        print(msg)
        report.append(msg)

    log("=" * 70)
    log("PIPELINE REPORT — ETAI-Project-2627 (Group 17)")
    log("=" * 70)

    # Load raw data and measure what cleaning fixes.
    data = load_data(data_config["path"])
    target = data_config["target"]
    drop_cols = data_config.get("drop_columns", [])
    feat_cols = [c for c in data.columns if c not in {target, *drop_cols}]
    n_rows = len(data)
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

    # Phase 1: cleaning + noise detection (MI permutation test).
    noise_df = detect_noise(data, data_config)
    noise_features = noise_df.loc[noise_df["is_noise"], "feature"].tolist()

    log("\n--- Exploration & cleaning ---")
    log(f"rows: {n_rows}")
    log(f"blank rows dropped: {n_blank}")
    log(f"negative values nulled: {neg_hits or 'none'}")
    log(f"noise features (MI p-value > 0.05): {noise_features or 'none'}")

    X, y = split_features_target(data, data_config)

    # Row-wise engineered features.
    fe_config = config.get("feature_engineering", [])
    X = add_features(X, fe_config)

    log("\n--- Feature engineering ---")
    log(f"row-wise features ({len(fe_config)}): "
        + ", ".join(spec["name"] for spec in fe_config))
    log("date features: purchase_dayofweek, purchase_month")

    # Hold out the latest purchases for the final (honest) evaluation.
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=config["test_set"]["size"], temporal=True
    )

    # Cross-validation used for model selection and tuning.
    cv_config = config["cv"]
    metrics = cv_config["metrics"]
    selection = cv_config["selection_metric"]
    if cv_config.get("temporal", False):
        cv = TimeSeriesSplit(n_splits=cv_config["n_splits"])
    else:
        cv = StratifiedKFold(
            n_splits=cv_config["n_splits"], shuffle=True, random_state=cv_config["random_state"]
        )

    # Auto-detect numeric vs categorical features by dtype.
    numeric_features, categorical_features = split_numeric_categorical(X, list(X.columns))
    prep = {
        **config["preprocessing"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    selection_cfg = config.get("feature_selection", {})
    tuning_cfg = config.get("tuning", {})

    # Tune and cross-validate every model; keep the best by the selection metric.
    comparison = {}
    tuning_params = {}
    best_name, best_pipeline, best_score = None, None, -1.0
    best_oof, best_y = None, None

    for model_cfg in config["models"]:
        name = model_cfg["name"]
        log(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg)

        # Optional Optuna hyperparameter search.
        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"],
            )
            tuning_params[name] = study.best_params
            log(f"  tuning CV {selection}: {study.best_value:.4f}")

        fold_scores, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, metrics)
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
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

    # F1-optimal threshold from the best model's out-of-fold predictions.
    valid = ~np.isnan(best_oof)
    precision, recall, thresholds = precision_recall_curve(best_y[valid], best_oof[valid])
    f1_curve = 2 * precision * recall / (precision + recall)
    best_threshold = float(thresholds[np.argmax(f1_curve[:-1])])

    # Honest evaluation: fit the best model on train and evaluate on the held-out test.
    log(f"\n=== Best model: {best_name} (threshold {best_threshold:.4f}) ===")
    best_pipeline.fit(X_train, y_train)

    # Feature-selection result of the final (best) pipeline.
    log("\n--- Feature selection ---")
    if selection_cfg.get("enabled", False):
        support = best_pipeline.named_steps["select"].get_support()
        ordered = prep["numeric_features"] + prep["categorical_features"]
        kept = [name for name, s in zip(ordered, support) if s]
        log(f"method: VoteSelector (RF + GBM + L1-LR), "
            f"min_votes={selection_cfg.get('min_votes', 2)}")
        log(f"kept {len(kept)} / {len(ordered)}: {', '.join(kept)}")
    else:
        log("feature selection: off")

    # Tuning summary for the winner.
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

    # Final model: refit on the full training data and write the Kaggle submission.
    best_pipeline.fit(X, y)
    save_model(best_pipeline, model_dir / "best_model.joblib")

    test = load_data(data_config["test_path"])
    ids = test["ID"]
    test = clean_data(test, data_config, drop_blank_rows=False)
    test = join_table(test, data_config.get("join_path"), data_config.get("join_key"), join_features)
    test = add_date_features(test, date_col)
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

    # Persist the full report and the threshold.
    (results_dir / "threshold.txt").write_text(f"{best_threshold:.6f}")
    (results_dir / "test_report.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()
