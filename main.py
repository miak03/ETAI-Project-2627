"""Train, tune and compare classification pipelines, evaluate the best on the test set,
and write the Kaggle submission."""
import re
import time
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
from sklearn.model_selection import StratifiedKFold

from src.data import join_table, load_data, split_numeric_categorical
from src.evaluate import cross_validate_pipeline, customer_report, f1_optimal_threshold
from src.features import add_date_features, add_features
from src.model import build_pipeline
from src.preprocessing import clean_data, split_features_target, split_train_test
from src.results import save_comparison, save_model
from src.splits import date_gap_holdout, date_gap_splits, describe_splits
from src.tuning import nested_cross_validate, summarize_nested, tune_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    data_config = config["data"]

    # Load raw data, clean, join extra features, add date features, sort by date.
    data = load_data(data_config["path"])
    data = clean_data(data, data_config)

    join_features = data_config.get("join_features", [])
    data = join_table(data, data_config.get("join_path"), data_config.get("join_key"), join_features)

    date_col = data_config.get("date_column")
    data = add_date_features(data, date_col)
    if date_col and date_col in data.columns:
        data = data.sort_values(date_col, key=pd.to_datetime)

    dates = pd.to_datetime(data[date_col]).reset_index(drop=True)  # aligned with X (same order)
    X, y = split_features_target(data, data_config)
    # Customer ids stay in X only for weighting/evaluation; the preprocessor never uses them as a feature.
    customer_col = data_config["customer_column"]
    X[customer_col] = data[customer_col].to_numpy()

    # Row-wise engineered features.
    fe_config = config.get("feature_engineering", [])
    X = add_features(X, fe_config).drop(columns=data_config.get("drop_after_features", []))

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
    if cv_config.get("temporal", False):
        cv = date_gap_splits(dates_train, cv_config["n_splits"], gap_days)
        print("\n=== Splits (date ranges and row counts) ===")
        print(describe_splits(cv, dates_train).to_string(index=False))
        print(describe_splits([(train_idx, test_idx)], dates, ["holdout"]).to_string(index=False, header=False))
    else:
        cv = StratifiedKFold(
            n_splits=cv_config["n_splits"], shuffle=True, random_state=cv_config["random_state"]
        )

    # Auto-detect numeric vs categorical features by dtype.
    feature_columns = [c for c in X.columns if c != customer_col]
    numeric_features, categorical_features = split_numeric_categorical(X, feature_columns)
    prep = {
        **config["preprocessing"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    selection_cfg = config.get("feature_selection", {})
    tuning_cfg = config.get("tuning", {})
    weight_column = customer_col if config.get("training", {}).get("customer_weighting", False) else None
    counts = X[customer_col].value_counts()  # rows per customer, used only to weight the evaluation
    top_n = config["evaluation"]["top_customers"]
    customer_scores = {}

    # Tune and cross-validate every model; keep the best by the selection metric.
    comparison, normal_cv = {}, {}
    best_name, best_pipeline, best_score = None, None, -1.0
    best_oof, best_y = None, None

    for model_cfg in config["models"]:
        name = model_cfg["name"]
        print(f"\n=== {name} ===")
        pipeline = build_pipeline(prep, model_cfg, selection_cfg, weight_column)

        # Optional Optuna hyperparameter search.
        search_space = tuning_cfg.get("search_spaces", {}).get(name)
        if tuning_cfg.get("enabled", False) and search_space:
            pipeline, study = tune_pipeline(
                pipeline, X_train, y_train, cv, selection, search_space,
                tuning_cfg["n_trials"], tuning_cfg["random_state"], tuning_cfg.get("n_jobs", 1),
            )
            print(f"  tuning CV {selection}: {study.best_value:.4f}")

        fold_scores, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, metrics)
        comparison[name] = {
            m: f"{fold_scores[m].mean():.4f} ± {fold_scores[m].std():.4f}" for m in metrics
        }
        customer_scores[name] = customer_report(
            y_train, oof, f1_optimal_threshold(y_train.to_numpy(), oof), X_train[customer_col], counts, top_n
        )
        mean = fold_scores[selection].mean()
        normal_cv[name] = mean
        print(f"  CV {selection}: {mean:.4f} ± {fold_scores[selection].std():.4f}")
        if mean > best_score:
            best_name, best_pipeline, best_score = name, pipeline, mean
            best_oof, best_y = oof, y_train

    comparison_df = pd.DataFrame(comparison).T
    print("\n=== Model comparison (CV on train, mean ± std) ===")
    print(comparison_df.to_string())

    output = config["output"]
    results_dir = Path(output["results_dir"])
    model_dir = Path(output["model_dir"])
    results_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    save_comparison(comparison_df, results_dir / "comparison.csv")
    customer_df = pd.DataFrame(customer_scores).T
    print(f"\n=== Out-of-fold scores: plain, customer-weighted, without the {top_n} biggest customers ===")
    print(customer_df.round(4).to_string())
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
                build_pipeline(prep, model_cfg, selection_cfg, weight_column),  # same untuned pipeline
                X_train, y_train, dates_train, cv, metrics, selection, tuning_cfg["search_spaces"][name],
                nested_cfg["n_trials"], tuning_cfg["random_state"], cv_config["n_splits"], gap_days,
                tuning_cfg.get("n_jobs", 1), nested_cfg.get("min_inner_train_rows", 300), name,
            ))
            print(f"\n  nested CV {name}: {time.time() - start:.0f}s")
        nested_folds = pd.concat(nested_folds, ignore_index=True)
        nested_df = summarize_nested(nested_folds, selection, normal_cv)
        print(f"\n=== Nested CV ({selection}; outer = date-gap folds, inner tuning {nested_cfg['n_trials']} trials) ===")
        print(nested_df.round(4).to_string(index=False))
        reduced = nested_folds[nested_folds.inner_splits < cv_config["n_splits"]]
        if len(reduced):
            print("  outer folds with fewer inner splits than cv.n_splits (small training part):")
            print(reduced[["model", "outer_fold", "train_rows", "inner_splits"]].to_string(index=False))
        normal_order = list(nested_df.sort_values("rank_normal").model)
        nested_order = list(nested_df.model)
        print("  ranking (nested outer score):", " > ".join(nested_order))
        print("  ranking (normal CV):         ", " > ".join(normal_order))
        print("  -> the ranking", "is the same." if nested_order == normal_order else "DIFFERS from the normal run.")
        nested_df.to_csv(results_dir / "nested_cv.csv", index=False)
        nested_folds.to_csv(results_dir / "nested_cv_folds.csv", index=False)

    # F1-optimal threshold from the best model's out-of-fold predictions.
    best_threshold = f1_optimal_threshold(best_y.to_numpy(), best_oof)

    # Honest evaluation: fit the best model on train and evaluate on the held-out test.
    print(f"\n=== Best model: {best_name} (threshold {best_threshold:.4f}) ===")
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
    holdout_customers = customer_report(y_test, y_prob, best_threshold, X_test[customer_col], counts, top_n)
    print("  customer view:", {m: round(v, 4) for m, v in holdout_customers.items()})

    # Persist the threshold and test report.
    (results_dir / "threshold.txt").write_text(f"{best_threshold:.6f}")
    with open(results_dir / "test_report.txt", "w") as f:
        f.write(f"best_model: {best_name}\n")
        f.write(f"threshold: {best_threshold:.6f}\n")
        for m, v in test_metrics.items():
            f.write(f"{m}: {v:.4f}\n")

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
    print(f"\nSaved submission ({len(submission)} rows) to {submission_path}")


if __name__ == "__main__":
    main()
