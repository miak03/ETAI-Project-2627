"""
Entry point for one experiment: assess ONE model on one task and add it to the scoreboard.

    python main.py                                   # classification, the model named in config.yaml
    python main.py --task regression                 # spend_next_90d, regression.model
    python main.py --model lightgbm                  # any model listed in the config
    python main.py --config my_config.yaml

Flow:
    load -> clean -> join clientes -> features -> date-gap folds + hold-out (latest 20%)
    -> no-model floor on the same folds -> untuned CV
    -> if tuning.enabled: (nested CV) + Optuna on the folds -> tuned CV
    -> classification: F1 threshold from the out-of-fold probabilities
    -> fit on the training part, evaluate on the hold-out
    -> report (results/run_<id>.txt) + one row on the scoreboard (results/runs.csv)

Nothing is saved for deployment here; that is train.py. To assess several models on the same folds
in one go, run compare_models.py.
"""
import argparse

import yaml

from src.experiment import assess_classifier, assess_regressor, setup_classification, setup_regression
from src.results import save_run, save_scores, scoreboard_text

BOARD_COLUMNS = ["run", "model", "tuned", "feature_selection", "mean", "std", "untuned", "floor"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--model", help="model name from the config (default: the config's choice)")
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def main():
    args = parse_args("Assess one model and add it to the scoreboard.")
    config = load_config(args.config)
    regression = args.task == "regression"
    model = args.model or (config["regression"]["model"] if regression else config["model"])

    if model == "auto":
        raise SystemExit("The configured model is 'auto' (chosen by train.py). Pass --model <name> to assess one model.")
    print(f"Task: {args.task}   |   model: {model}")
    ctx = setup_regression(config) if regression else setup_classification(config)
    print(f"Data: {len(ctx['X_train'])} training rows   |   {len(ctx['X_holdout'])} hold-out rows (latest period)")
    result = (assess_regressor if regression else assess_classifier)(ctx, model)

    output = config["output"]
    runs = save_scores(output["scoreboard"], result["row"])
    board = scoreboard_text(runs, args.task, result["row"]["metric"],
                            BOARD_COLUMNS + (["holdout_rmse"] if regression else ["threshold", "holdout_f1"]))
    print(f"\nScoreboard ({args.task}, best first)\n{board}")
    path = save_run(output["results_dir"], result["row"]["run"],
                    f"{ctx['header']}\n\n{'=' * 70}\n{result['report']}\n\nScoreboard:\n{board}\n")
    print(f"\nFull report: {path}")


if __name__ == "__main__":
    main()
