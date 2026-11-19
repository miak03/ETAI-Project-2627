"""
Train the deployed models: from the raw data to a saved model, so predicting never retrains.

    python train.py                        # both tasks
    python train.py --task classification  # only the classifier (config: model)
    python train.py --task regression      # only the regressor   (config: regression.model)

For each task: the same assessment as main.py (tuning on the date-gap folds, F1 threshold from the
out-of-fold probabilities, hold-out evaluation), then the tuned pipeline is refit on every training
row and saved with what prediction needs (threshold, log target, model name) to output.*_path.

With model / regression.model = "auto" every model of the task is assessed (as compare_models.py does),
the winner is picked by the `selection` rule in config.yaml and only the winner is refit and saved.
A model name instead pins that model (only it is assessed).
"""
import argparse
import time
from datetime import datetime

from main import load_config
from src.experiment import assess_classifier, assess_regressor, refit, setup_classification, setup_regression
from src.results import save_model, save_run, save_scores
from src.selection import select_model


def train(task: str, config: dict) -> None:
    regression = task == "regression"
    setting = config["regression"]["model"] if regression else config["model"]
    listed = config["regression"]["models"] if regression else config["models"]
    print(f"\n=== Training the {task} model: {setting} ===")
    ctx = setup_regression(config) if regression else setup_classification(config)
    assess = assess_regressor if regression else assess_classifier
    output = config["output"]

    selection, reports = None, []
    if setting == "auto":
        results = []
        for model_cfg in listed:
            print(f"--- assessing {model_cfg['name']} ---", flush=True)
            result = assess(ctx, model_cfg["name"])
            save_scores(output["scoreboard"], result["row"])
            results.append(result)
            reports.append(f"{'=' * 70}\n{result['report']}")
        metric = results[0]["row"]["metric"]
        selection = select_model(results, config.get("selection", {}), task, metric)
        print("\n" + selection["text"])
        result = next(r for r in results if r["name"] == selection["name"])
        model = result["name"]
    else:
        model = setting
        result = assess(ctx, model)
        reports.append(result["report"])
    pipeline = refit(ctx, result)

    bundle = {
        "task": task, "model": model, "pipeline": pipeline, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_rows": len(ctx["X"]), "best_params": result["best_params"], "kept_features": result["kept"],
        "holdout": result["holdout"],
        "threshold": None if regression else result["threshold"],
        "log_target": result["log_target"] if regression else None,
        "selection_rule": selection["rule"] if selection else f"pinned: {model}",
        "selection_table": selection["table"] if selection else None,
        "selection_why": selection["why"] if selection else None,
    }
    path = output["regressor_path"] if regression else output["classifier_path"]
    save_model(bundle, path)
    run = result["row"]["run"] + "_train"
    save_scores(output["scoreboard"], {**result["row"], "run": run})
    save_run(output["results_dir"], run,
             f"{ctx['header']}\n\n" + (selection["text"] + "\n\n" if selection else "")
             + "\n\n".join(reports) + f"\n\nChosen model: {model}. Refit on all {len(ctx['X'])} training rows "
             f"and saved to {path}\n")
    print(f"  saved {model} to {path} (refit on all {len(ctx['X'])} rows)")


def main():
    parser = argparse.ArgumentParser(description="Train and save the deployed model(s).")
    parser.add_argument("--task", choices=["classification", "regression", "both"], default="both")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    start = time.time()
    for task in (["classification", "regression"] if args.task == "both" else [args.task]):
        train(task, config)
    print(f"\nTotal run time: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
