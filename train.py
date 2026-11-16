"""
Train the deployed models: from the raw data to a saved model, so predicting never retrains.

    python train.py                        # both tasks
    python train.py --task classification  # only the classifier (config: model)
    python train.py --task regression      # only the regressor   (config: regression.model)

For each task: the same assessment as main.py (tuning on the date-gap folds, F1 threshold from the
out-of-fold probabilities, hold-out evaluation), then the tuned pipeline is refit on every training
row and saved with what prediction needs (threshold, log target, model name) to output.*_path.
"""
import argparse
from datetime import datetime

from main import load_config
from src.experiment import assess_classifier, assess_regressor, refit, setup_classification, setup_regression
from src.results import save_model, save_run, save_scores


def train(task: str, config: dict) -> None:
    regression = task == "regression"
    model = config["regression"]["model"] if regression else config["model"]
    print(f"\n=== Training the {task} model: {model} ===")
    ctx = setup_regression(config) if regression else setup_classification(config)
    result = (assess_regressor if regression else assess_classifier)(ctx, model)
    pipeline = refit(ctx, result)

    bundle = {
        "task": task, "model": model, "pipeline": pipeline, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_rows": len(ctx["X"]), "best_params": result["best_params"], "kept_features": result["kept"],
        "holdout": result["holdout"],
        "threshold": None if regression else result["threshold"],
        "log_target": result["log_target"] if regression else None,
    }
    output = config["output"]
    path = output["regressor_path"] if regression else output["classifier_path"]
    save_model(bundle, path)
    save_scores(output["scoreboard"], {**result["row"], "run": result["row"]["run"] + "_train"})
    save_run(output["results_dir"], result["row"]["run"] + "_train",
             f"{ctx['header']}\n\n{'=' * 70}\n{result['report']}\n\n"
             f"Refit on all {len(ctx['X'])} training rows and saved to {path}\n")
    print(f"  saved to {path} (refit on all {len(ctx['X'])} rows)")


def main():
    parser = argparse.ArgumentParser(description="Train and save the deployed model(s).")
    parser.add_argument("--task", choices=["classification", "regression", "both"], default="both")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    for task in (["classification", "regression"] if args.task == "both" else [args.task]):
        train(task, config)


if __name__ == "__main__":
    main()
