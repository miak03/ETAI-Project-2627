"""Before/after measurements for the model-changing fixes of the review round (reports/FIXES_ROUND.md).

    python reports/experiments/fix_check.py A1        # document_series dropped from the model inputs
    python reports/experiments/fix_check.py A2        # regression with the classification preprocessing settings
    python reports/experiments/fix_check.py A3        # class weighting: none for all vs balanced for all (full auto selection, tuned)

Classification is measured with the DEPLOYED settings (the saved random forest's tuned hyperparameters, rebuilt into a pipeline for the changed inputs),
date-gap folds, the threshold from out-of-fold probabilities only; regression with the deployed linear regression. Nothing is written to models/ or results/.
"""
import copy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.experiment import find_model, setup_classification, setup_regression
from src.metrics import (build_scorers, choose_threshold, corrected_paired_test, cross_validate_pipeline, fold_f1_at_threshold, regression_metrics,
                         validation_train_ratio)
from src.model import build_pipeline


def deployed_params():
    return joblib.load(ROOT / load_config("config.yaml")["output"]["classifier_path"])["best_params"]


def measure_classifier(config, params, model_name="random_forest") -> dict:
    ctx = setup_classification(config)
    pipe = build_pipeline(ctx["prep"], find_model(config["models"], model_name), config.get("feature_selection"), customer_column=ctx["weight_column"])
    pipe.set_params(**params)
    scores, oof = cross_validate_pipeline(pipe, ctx["X_train"], ctx["y_train"], ctx["cv"], build_scorers(["roc_auc"]), "roc_auc")
    thr = choose_threshold(ctx["y_train"], oof, ctx["cv"], config.get("threshold", {}))["used"]
    fold_f1 = fold_f1_at_threshold(ctx["y_train"], oof, ctx["cv"], thr)
    prob = pipe.fit(ctx["X_train"], ctx["y_train"]).predict_proba(ctx["X_holdout"])[:, 1]
    y = ctx["y_holdout"].to_numpy()
    return {"fold_f1": fold_f1, "fold_auc": scores["validation"].to_numpy(), "threshold": thr, "hold_f1": f1_score(y, (prob >= thr).astype(int)),
            "hold_auc": roc_auc_score(y, prob), "ratio": validation_train_ratio(ctx["cv"]), "n_inputs": ctx["X_train"].shape[1]}


def measure_regressor(config, model_name="linear_regression") -> dict:
    ctx = setup_regression(config)
    reg = config["regression"]
    pipe = build_pipeline(ctx["prep"], find_model(reg["models"], model_name), reg.get("feature_selection", config.get("feature_selection")), target_type="continuous")
    scorers = build_scorers(reg["metrics"], regression=True)
    scores, _ = cross_validate_pipeline(pipe, ctx["X_train"], np.log1p(ctx["y_train"]), ctx["cv"], scorers, reg["selection_metric"], regression=True)
    pred = np.expm1(pipe.fit(ctx["X_train"], np.log1p(ctx["y_train"])).predict(ctx["X_holdout"]))
    return {"fold_rmse": -scores["validation"].to_numpy(), "hold": regression_metrics(ctx["y_holdout"], pred), "ratio": validation_train_ratio(ctx["cv"]),
            "kept": len([c for c in ctx["X_train"].columns])}


ms = lambda a: f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"


def compare_classifier(label_a, a, label_b, b):
    diff = b["fold_f1"] - a["fold_f1"]
    plain, corr = stats.ttest_rel(b["fold_f1"], a["fold_f1"]), corrected_paired_test(b["fold_f1"], a["fold_f1"], a["ratio"])
    print(f"{'':28s} {'CV F1 mean ± sd':>18s} {'CV ROC-AUC':>18s} {'threshold':>9s} {'hold-out F1':>11s} {'hold-out AUC':>12s}")
    for label, r in ((label_a, a), (label_b, b)):
        print(f"{label:28s} {ms(r['fold_f1']):>18s} {ms(r['fold_auc']):>18s} {r['threshold']:9.4f} {r['hold_f1']:11.4f} {r['hold_auc']:12.4f}")
    print(f"per-fold F1 {label_a}: {np.round(a['fold_f1'], 4).tolist()}\nper-fold F1 {label_b}: {np.round(b['fold_f1'], 4).tolist()}")
    print(f"paired F1 difference ({label_b} - {label_a}): per fold {np.round(diff, 4).tolist()}, mean {diff.mean():+.4f}, paired t p = {plain.pvalue:.3f}, corrected p = {corr['p_value']:.3f}")
    return diff.mean(), plain.pvalue


def a1():
    config = load_config("config.yaml")
    train = pd.read_csv(ROOT / config["data"]["path"]); test = pd.read_csv(ROOT / config["data"]["test_path"])
    train["year"] = pd.to_datetime(train.purchase_date).dt.year
    print("document_series by year (train):"); print(pd.crosstab(train.year, train.document_series).to_string())
    print("document_series in the Kaggle test set:", test.document_series.value_counts().to_dict())
    params = deployed_params()
    before = measure_classifier(config, params)
    changed = copy.deepcopy(config)
    changed["data"]["drop_columns"] = [*changed["data"]["drop_columns"], "document_series"]
    after = measure_classifier(changed, params)
    print(f"\nmodel inputs before {before['n_inputs']}, after {after['n_inputs']} (all columns of X, incl. the customer id used for weighting)\n")
    compare_classifier("A1 before (series kept)", before, "A1 after (series dropped)", after)


def a2():
    config = load_config("config.yaml")          # the unified state (the regression-only blocks were removed after this measurement)
    old = copy.deepcopy(config)
    old["regression"]["preprocessing"] = {"categorical_strategy": "most_frequent", "min_level_count": None}
    old["regression"]["feature_selection"] = {"enabled": True, "min_votes": 2, "random_state": 42}
    print("old regression settings: most-frequent categories, no rare-level grouping, min_votes 2")
    print("classification settings:", {k: v for k, v in config["preprocessing"].items() if k in ("categorical_strategy", "min_level_count", "encoder", "scaler")},
          "| feature_selection:", config["feature_selection"])
    before, after = measure_regressor(old), measure_regressor(config)
    diff = after["fold_rmse"] - before["fold_rmse"]
    plain, corr = stats.ttest_rel(after["fold_rmse"], before["fold_rmse"]), corrected_paired_test(before["fold_rmse"], after["fold_rmse"], before["ratio"])
    print(f"\n{'':34s} {'CV RMSE (EUR)':>20s} {'hold-out RMSE':>14s} {'MAE':>9s} {'R2':>8s}")
    for label, r in (("A2 before (regression-only settings)", before), ("A2 after (classification settings)", after)):
        print(f"{label:34s} {np.mean(r['fold_rmse']):9.1f} ± {np.std(r['fold_rmse'], ddof=1):6.1f}     {r['hold']['rmse']:14.1f} {r['hold']['mae']:9.1f} {r['hold']['r2']:8.4f}")
    print(f"per-fold RMSE before {np.round(before['fold_rmse'], 1).tolist()}\nper-fold RMSE after  {np.round(after['fold_rmse'], 1).tolist()}")
    print(f"paired RMSE difference (after - before): {np.round(diff, 1).tolist()}, mean {diff.mean():+.1f}, paired t p = {plain.pvalue:.3f}, corrected p = {corr['p_value']:.3f} (positive = after is worse)")


if __name__ == "__main__":
    {"A1": a1, "A2": a2}[sys.argv[1]]()
