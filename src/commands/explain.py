"""
explain: SHAP explanations of the saved classifier and regressor, plus cross-checks.

    python main.py explain

Uses the saved models (trains first if they are missing). Plots go to reports/explain/ (tracked by git),
the summary tables to reports/explain/summary.md. See src/explain.py for the scales.
"""
from pathlib import Path

from src.commands import train
from src.explain import build_explainers
from src.results import load_model


def add_arguments(parser) -> None:
    parser.add_argument("--out", default="reports/explain", help="folder for the plots and the summary")


def ensure_models(config: dict) -> None:
    """Train both tasks when a saved model is missing; warn when they were trained with another config."""
    output = config["output"]
    if not all(Path(output[k]).exists() for k in ("classifier_path", "regressor_path")):
        print("=== Saved models missing: training both models first ===")
        train.train_tasks(config, "both")
    else:
        up_to_date, why = train.models_status(config)
        if not up_to_date:
            print(f"WARNING: {why}. Explaining the saved models anyway; run `python main.py --retrain` to refresh them.")


def run(args, config: dict) -> None:
    ensure_models(config)
    classifier, regressor = (load_model(config["output"][k]) for k in ("classifier_path", "regressor_path"))
    if classifier["model"] == "ensemble":
        raise SystemExit("explain works on one model, and the saved classifier is an ensemble (model: \"ensemble\"). "
                         "Set model back to \"auto\" or a model name and train again to explain it.")
    from src import explain_report
    explain_report.run(config, classifier, regressor, Path(args.out))
