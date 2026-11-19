"""
Assess several models on the SAME folds in one run, and compare them.

    python compare_models.py                                     # every classifier in config.yaml
    python compare_models.py --task regression                   # every regressor
    python compare_models.py --models xgboost lightgbm           # only these

Each model goes through exactly what main.py does (floor, untuned CV, tuning, tuned CV, threshold,
hold-out) and gets its own row on the scoreboard. On top, a comparison table and a corrected paired
t-test of every model against the best one, on the per-fold scores, so a small gap is not mistaken
for a real difference. If nested_cv.enabled, the nested ranking is compared with the normal one.
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from main import load_config
from src.evaluate import corrected_paired_test, validation_train_ratio
from src.experiment import assess_classifier, assess_regressor, setup_classification, setup_regression
from src.results import save_run, save_scores
from src.tuning import summarize_nested


def main():
    parser = argparse.ArgumentParser(description="Assess several models on the same folds and compare them.")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--models", nargs="+", help="model names from the config (default: all)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    regression = args.task == "regression"
    listed = config["regression"]["models"] if regression else config["models"]
    names = args.models or [m["name"] for m in listed]

    ctx = setup_regression(config) if regression else setup_classification(config, with_noise_scan=True)
    assess = assess_regressor if regression else assess_classifier
    print(f"Task: {args.task}   |   models: {', '.join(names)}")
    print(f"Data: {len(ctx['X_train'])} training rows   |   {len(ctx['X_holdout'])} hold-out rows\n")

    results, reports = [], []
    for name in names:
        print(f"=== {name} ===", flush=True)
        result = assess(ctx, name)
        save_scores(config["output"]["scoreboard"], result["row"])
        results.append(result)
        reports.append(f"{'=' * 70}\n{result['report']}")

    # Comparison table: CV mean ± std of every metric, plus the hold-out scores.
    metrics = config["regression"]["metrics"] if regression else config["cv"]["metrics"]
    table = pd.DataFrame({
        r["name"]: {**{m: f"{r['fold_scores'][m].mean():.4f} ± {r['fold_scores'][m].std():.4f}" for m in metrics},
                    **{f"holdout_{k}": round(v, 4) for k, v in r["holdout"].items()},
                    **({} if regression else {"threshold": round(r["threshold"], 4)})}
        for r in results}).T
    selection = results[0]["row"]["metric"]
    table = table.loc[sorted(table.index, key=lambda n: -next(r["row"]["mean"] for r in results if r["name"] == n))]

    # Corrected paired t-test of each model against the best (same folds).
    best = max(results, key=lambda r: r["row"]["mean"])
    ratio = validation_train_ratio(ctx["cv"]) if isinstance(ctx["cv"], list) else 1 / (config["cv"]["n_splits"] - 1)
    tests = pd.DataFrame({
        r["name"]: corrected_paired_test(best["fold_scores"]["validation"], r["fold_scores"]["validation"], ratio)
        for r in results if r is not best}).T

    lines = [f"=== Model comparison ({args.task}, CV on the training part, mean ± std; best by {selection} first) ===",
             table.to_string(),
             "", f"=== Corrected paired t-test: {best['name']} vs each model ({selection}, per fold) ===",
             tests.to_string(float_format=lambda v: f"{v:.4f}") if len(tests) else "(only one model)"]

    nested = [r["nested_folds"] for r in results if r.get("nested_folds") is not None]
    if nested:
        summary = summarize_nested(pd.concat(nested, ignore_index=True), selection,
                                   {r["name"]: r["row"]["mean"] for r in results})
        same = list(summary.model) == list(summary.sort_values("rank_normal").model)
        lines += ["", "=== Nested CV (honest estimate of tune-then-refit) ===",
                  summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
                  "  -> the ranking " + ("is the same as the normal CV." if same else "DIFFERS from the normal CV.")]
    text = "\n".join(lines)
    print("\n" + text)

    run = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_compare_{args.task}"
    Path(config["output"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(config["output"]["results_dir"]) / f"comparison_{args.task}.csv")
    path = save_run(config["output"]["results_dir"], run, f"{ctx['header']}\n\n{text}\n\n" + "\n\n".join(reports))
    print(f"\nFull report: {path}")


if __name__ == "__main__":
    main()
