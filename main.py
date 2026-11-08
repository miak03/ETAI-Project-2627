"""Train, tune and compare classification pipelines; evaluate the best on the test set."""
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

from src.data import load_data
from src.evaluate import cross_validate_pipeline
from src.features import add_features
from src.model import build_pipeline
from src.preprocessing import clean_data, split_features_target, split_train_test
from src.results import save_comparison, save_model
from src.tuning import tune_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def main():
    # Load config, read the raw data, clean it, and split features from target.
    config = load_config()
    data = load_data(config["data"]["path"])
    data = clean_data(data, config["data"])

    # Respect temporal order: sort by date (test rows are later purchases).
    date_col = config["data"].get("date_column")
    if date_col and date_col in data.columns:
        data = data.sort_values(date_col, key=pd.to_datetime)

    X, y = split_features_target(data, config["data"])

    # Config-driven feature engineering (row-wise, leak-safe).
    fe_config = config.get("feature_engineering", [])
    X = add_features(X, fe_config)

    # Hold out the latest purchases for the final (honest) evaluation.
    X_train, X_test, y_train, y_test = split_train_test(
        X, y,
        test_size=config["test_set"]["size"],
        temporal=True,
    )

    # Cross-validation used for model selection and tuning.
    cv_config = config["cv"]
    metrics = cv_config["metrics"]
    selection = cv_config["selection_metric"]
    # Time-series CV (no shuffle) when temporal, otherwise stratified shuffle.
    if cv_config.get("temporal", False):
        cv = TimeSeriesSplit(n_splits=cv_config["n_splits"])
    else:
        cv = StratifiedKFold(
            n_splits=cv_config["n_splits"], shuffle=True, random_state=cv_config["random_state"]
        )

    prep = {
        **config["preprocessing"],
        "numeric_features": config["preprocessing"]["numeric_features"] + [f["name"] for f in fe_config],
    }
    selection_cfg = config.get("feature_selection", {})
    tuning_cfg = config.get("tuning", {})

    comparison = {}
    best_name, best_pipeline, best_score = None, None, -1.0
    best_oof, best_y = None, None

    # Train, tune and cross-validate every model in config.
    for model_cfg in config["models"]:
        name = model_cfg["name"]
        print(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg)

        # Optional Optuna hyperparameter search (skip if disabled or no search space).
        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"],
            )
            print(f"  tuning CV {selection}: {study.best_value:.4f}")

        # Estimate the model's performance with cross-validation.
        fold_scores, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, metrics)
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
        mean = fold_scores[selection].mean()
        print(f"  CV {selection}: {mean:.4f} ± {fold_scores[selection].std():.4f}")
        if mean > best_score:
            best_name, best_pipeline, best_score = name, pipeline, mean
            best_oof, best_y = oof, y_train

    # Print and save the model comparison table.
    comparison_df = pd.DataFrame(comparison).T
    print("\n=== Model comparison (CV on train, mean ± std) ===")
    print(comparison_df.to_string())

    output = config["output"]
    results_dir = Path(output["results_dir"])
    model_dir = Path(output["model_dir"])
    results_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    save_comparison(comparison_df, results_dir / "comparison.csv")

    # Refit the best model on the full training set and evaluate it on the test set.
    print(f"\n=== Best model: {best_name} ===")

    # F1-optimal decision threshold from the best model's out-of-fold predictions.
    valid = ~np.isnan(best_oof)
    precision, recall, thresholds = precision_recall_curve(best_y[valid], best_oof[valid])
    f1_curve = 2 * precision * recall / (precision + recall)
    best_threshold = float(thresholds[np.argmax(f1_curve[:-1])])
    print(f"  F1-optimal threshold: {best_threshold:.4f}")

    best_pipeline.fit(X_train, y_train)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= best_threshold).astype(int)

    test_metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "average_precision": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
    }
    for m, v in test_metrics.items():
        print(f"  {m}: {v:.4f}")

    # Persist the trained model, the threshold and the test report.
    save_model(best_pipeline, model_dir / "best_model.joblib")
    (results_dir / "threshold.txt").write_text(f"{best_threshold:.6f}")
    with open(results_dir / "test_report.txt", "w") as f:
        f.write(f"best_model: {best_name}\n")
        f.write(f"threshold: {best_threshold:.6f}\n")
        for m, v in test_metrics.items():
            f.write(f"{m}: {v:.4f}\n")

    print(f"\nSaved model to {model_dir / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
