"""
The single entry point of the project.

    python main.py                  # the whole pipeline: train (only if needed) -> batch prediction
    python main.py --retrain        # same, but always train first

    python main.py train [--task classification|regression|both]
    python main.py predict
    python main.py client --id <ID> | --file <csv> | --json '<json>'
    python main.py compare [--task ...] [--models ...]
    python main.py assess --model <name> [--task ...]
    python main.py explain
    python main.py calibration
    python main.py evaluate
    python main.py experiment
    python main.py dashboard

Every command accepts --config <file> (default config.yaml).

With no command, the saved models are reused if both exist and were trained with the current config
(a hash of the config sections that decide the model is stored in each saved model); otherwise both
tasks are trained first (including the automatic model choice). Then the Kaggle submission and the
spend predictions are written.
"""
import argparse
import os

os.environ.setdefault("TQDM_DISABLE", "1")     # no progress bars from shap; set before tqdm is imported

from src.commands import assess, client, calibration, compare, dashboard, evaluate, experiment, explain, predict, train
from src.config import load_config

COMMANDS = {
    "train": (train, "train and save the deployed models (classification and/or regression)"),
    "predict": (predict, "batch prediction for test.csv with the saved models (Kaggle submission + spend)"),
    "client": (client, "score one purchase (--id, --file or --json) with the saved models"),
    "compare": (compare, "assess several models on the same folds and compare them"),
    "assess": (assess, "assess ONE model and add it to the scoreboard"),
    "explain": (explain, "SHAP explanations of the saved models (plots and summary in reports/explain/)"),
    "calibration": (calibration, "reliability plot and Brier score of the classifier, raw vs calibrated"),
    "evaluate": (evaluate, "expected spend over all hold-out customers (non-returners = 0 EUR), four-case error split, baselines"),
    "experiment": (experiment, "reproduce the classification-choice tables (weighting on/off, all classifiers)"),
    "dashboard": (dashboard, "start the Streamlit dashboard"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the whole pipeline, or one step of it.")
    parser.add_argument("--config", default="config.yaml", help="config file (default: config.yaml)")
    parser.add_argument("--retrain", action="store_true", help="(no command) train even if the saved models are up to date")
    sub = parser.add_subparsers(dest="command", metavar="command")
    for name, (module, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--config", default=argparse.SUPPRESS, help="config file (default: config.yaml)")
        module.add_arguments(p)
    return parser


def run_pipeline(args, config: dict) -> None:
    up_to_date, why = train.models_status(config)
    if args.retrain:
        print("=== --retrain: training both models ===")
    elif not up_to_date:
        print(f"=== Saved models not usable ({why}): training both models ===")
    if args.retrain or not up_to_date:
        train.train_tasks(config, "both")
        print("\n>>> Models: TRAINED just now.")
    else:
        print("=== >>> Models: REUSED (saved models exist and match the current config; use --retrain to force) ===")
    print("\n=== Batch prediction ===")
    predict.run(args, config)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.command is None:
        run_pipeline(args, config)
    else:
        if args.retrain:
            raise SystemExit("--retrain only applies to `python main.py` without a command (use `train` to train).")
        COMMANDS[args.command][0].run(args, config)


if __name__ == "__main__":
    main()
