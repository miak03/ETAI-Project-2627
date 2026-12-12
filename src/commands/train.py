"""
train: the deployed models, from the raw data to a saved model, so predicting never retrains.

    python main.py train                        # both tasks
    python main.py train --task classification  # only the classifier (config: model)
    python main.py train --task regression      # only the regressor   (config: regression.model)

Every saved bundle carries a hash of the config sections that decide the model (src/config.py), so
`python main.py` can tell whether the saved models still match the config.

For each task: the same assessment as `assess` (tuning on the date-gap folds, F1 threshold from the
out-of-fold probabilities, hold-out evaluation), then the tuned pipeline is refit on every training
row and saved with what prediction needs (threshold, log target, model name) to output.*_path.

With model / regression.model = "auto" every model of the task is assessed (as `compare` does),
the winner is picked by the `selection` rule in config.yaml and only the winner is refit and saved.
A model name instead pins that model (only it is assessed). model = "ensemble" (classification) assesses
the `ensemble.members` and saves the mean of their probabilities (notebooks/combining_models.ipynb).
"""
import time
import numpy as np
from datetime import datetime
from pathlib import Path

from src.calibration import calibrated_threshold, fit_calibrator
from src.conformal import choose_half_life, fit_conformal
from src.revenue_range import revenue_inputs
from src.config import config_hash
from src.drift import make_reference
from src.experiment import assess_classifier, assess_ensemble, assess_regressor, kept_features, refit, setup_classification, setup_regression
from src.results import library_versions, load_model, save_model, save_run, save_scores
from src.selection import select_model


def train(task: str, config: dict) -> None:
    regression = task == "regression"
    setting = config["regression"]["model"] if regression else config["model"]
    listed = config["regression"]["models"] if regression else config["models"]
    print(f"\n=== Training the {task} model: {setting} ===")
    ctx = setup_regression(config) if regression else setup_classification(config)
    assess = assess_regressor if regression else assess_classifier
    output = config["output"]

    selection, reports, results = None, [], []
    if setting == "auto":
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
        # "ensemble": the mean of the `ensemble.members` (classification only, config `ensemble`)
        result = assess_ensemble(ctx) if setting == "ensemble" and not regression else assess(ctx, model)
        reports.append(result["report"])
        results = [result]
    pipeline = refit(ctx, result)

    calibration = None if regression else config.get("calibration", {}).get("method")
    bundle = {
        "task": task, "model": model, "config_hash": config_hash(config), "pipeline": pipeline, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "versions": library_versions(),             # checked by load_model (a model should be loaded with the versions it was saved with)
        "training_rows": len(ctx["X"]), "best_params": result["best_params"], "kept_features": kept_features(pipeline),     # read from the REFIT pipeline (the feature selection is refit on all rows)
        "kept_features_assessment": result["kept"],  # what the assessment run (training part only) kept
        "holdout": result["holdout"],
        "threshold": None if regression else result["threshold"],
        "calibration": calibration,
        "calibrated_threshold": None,   # set below, once the calibrator exists
        "calibrator": fit_calibrator(calibration, result["oof"], ctx["y_train"]) if calibration else None,   # on the OOF of the training part
        "log_target": result["log_target"] if regression else None,
        "bias_correction": result["bias_correction"] if regression else None,   # regression.bias_correction, with its factor:
        "bias_factor": result["bias_factor"] if regression else None,           # estimated on the out-of-fold predictions of the training part
        "selection_rule": selection["rule"] if selection else f"pinned: {model}",
        "selection_table": selection["table"] if selection else None,
        "selection_why": selection["why"] if selection else None,
        # per-fold CV scores of every assessed model (date-gap folds): the selection metric, and F1 at the model's own
        # out-of-fold threshold for the classifier; for paired comparisons between runs
        "cv_fold_scores": {r["name"]: {"selection_metric": [float(v) for v in r["fold_scores"]["validation"]],
                                       **({} if regression else {"f1": [float(v) for v in r["fold_f1"]]})} for r in results},
    }
    if calibration:
        bundle["calibrated_threshold"] = calibrated_threshold(bundle)     # the raw threshold on the calibrated scale
    if regression:
        bundle.update(spend_uncertainty(config, ctx, result))
    else:      # the reference of every kept feature for the drift alarm (src/drift.py): decile edges and bin shares of the training rows
        oof = np.asarray(result["oof"], dtype=float)
        valid = ~np.isnan(oof)
        bundle["drift_reference"] = make_reference(ctx["X"], bundle["kept_features"], ctx["y"], float((oof[valid] >= result["threshold"]).mean()))
    path = output["regressor_path"] if regression else output["classifier_path"]
    save_model(bundle, path)
    run = result["row"]["run"] + "_train"
    save_scores(output["scoreboard"], {**result["row"], "run": run})
    save_run(output["results_dir"], run,
             f"{ctx['header']}\n\n" + (selection["text"] + "\n\n" if selection else "")
             + "\n\n".join(reports) + f"\n\nChosen model: {model}. Refit on all {len(ctx['X'])} training rows "
             f"and saved to {path}\nFeatures kept by the refit pipeline ({len(bundle['kept_features'])}): "
             + ", ".join(bundle["kept_features"]) + "\n")
    print(f"  saved {model} to {path} (refit on all {len(ctx['X'])} rows)")


def spend_uncertainty(config: dict, ctx: dict, result: dict) -> dict:
    """The conformal quantiles and the revenue-simulation inputs of the regressor, from its out-of-fold predictions on the training part."""
    settings = config.get("conformal", {})
    if not settings or result.get("oof") is None:
        return {}
    y_eur = ctx["y_train"].to_numpy(dtype=float)
    y_fit = np.log1p(y_eur) if result["log_target"] else y_eur
    half_life = settings.get("half_life_days", 120)
    if half_life == "auto":
        half_life, _ = choose_half_life(result["oof"], y_fit, ctx["dates_train"], ctx["cv"], settings.get("level", 0.8))
    return {"conformal": fit_conformal(result["oof"], y_fit, ctx["dates_train"], float(half_life), default=settings.get("version", "weighted"),
                                       level=settings.get("level", 0.8)),
            "revenue_simulation": revenue_inputs(result["oof"], y_fit, ctx["dates_train"], y_eur, float(half_life), settings.get("market_noise_correction", True))}


def add_arguments(parser) -> None:
    parser.add_argument("--task", choices=["classification", "regression", "both"], default="both")


def run(args, config: dict) -> None:
    train_tasks(config, args.task)


def train_tasks(config: dict, task: str = "both") -> None:
    start = time.time()
    for t in (["classification", "regression"] if task == "both" else [task]):
        train(t, config)
    print(f"\nTotal run time: {(time.time() - start) / 60:.1f} min")


def models_status(config: dict) -> tuple[bool, str]:
    """(models are up to date, why not): saved models exist and were trained with the current config."""
    current = config_hash(config)
    problems = []
    for task, key in (("classification", "classifier_path"), ("regression", "regressor_path")):
        path = Path(config["output"][key])
        if not path.exists():
            problems.append(f"{task} model missing ({path})")
        else:
            bundle = load_model(path)
            if bundle.get("config_hash") != current:
                problems.append(f"{task} model was trained with a different config ({path})")
            elif task == "regression" and bundle.get("bias_correction", "none") != config["regression"].get("bias_correction", "none"):
                problems.append(f"regressor was trained with bias_correction '{bundle.get('bias_correction', 'none')}', the config says "
                                f"'{config['regression'].get('bias_correction', 'none')}' ({path})")
    return not problems, "; ".join(problems)
