"""
experiment: the classification-choice measurement (reports/CLASSIFICATION_CHOICE.md).

    python main.py experiment                    # all classifiers, customer_weighting true and false
    python main.py experiment --models xgboost lightgbm

Every classifier of the config is tuned and cross-validated on the same date-gap folds and seeds, once with
customer_weighting on and once off (the setting in config.yaml is overridden for this run only; nothing is
saved for deployment and the scoreboard is not touched). It prints and writes, for each setting:
CV ROC-AUC and CV F1 (F1 at the model's own out-of-fold threshold) as mean ± std, the same on the last two
folds (report only), hold-out ROC-AUC and F1, the no-model floor (always predict 1), and the model the
`one_se` rule picks with selection.metric roc_auc and with f1. About 10 minutes.
"""
import copy
from pathlib import Path

import numpy as np

from src.experiment import assess_classifier, setup_classification
from src.selection import select_model


def add_arguments(parser) -> None:
    parser.add_argument("--models", nargs="+", help="model names from the config (default: all)")
    parser.add_argument("--out", default="results/experiment_classification.md", help="where to write the tables")


def measure(config: dict, names: list | None = None) -> dict:
    """{customer_weighting: {model name: assessment}} for both settings."""
    out = {}
    for weighting in (True, False):
        cfg = copy.deepcopy(config)
        cfg["training"]["customer_weighting"] = weighting
        ctx = setup_classification(cfg)
        out[weighting] = {}
        for model_cfg in cfg["models"]:
            if names and model_cfg["name"] not in names:
                continue
            print(f"[customer_weighting={weighting}] assessing {model_cfg['name']} ...", flush=True)
            out[weighting][model_cfg["name"]] = assess_classifier(ctx, model_cfg["name"], log=lambda *a: None)
    return out


def tables(results: dict, config: dict) -> str:
    """The comparison tables as markdown."""
    ms = lambda a: f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"
    out = []
    for weighting, models in results.items():
        out += [f"\n### customer_weighting = {str(weighting).lower()}\n",
                "| model | CV ROC-AUC | CV F1 | last 2 folds ROC-AUC | last 2 folds F1 | threshold | hold-out ROC-AUC | hold-out F1 |",
                "|---|---|---|---|---|---|---|---|"]
        for name, r in models.items():
            roc, f1 = r["fold_scores"]["validation"].to_numpy(), r["fold_f1"]
            out.append(f"| {name} | {ms(roc)} | {ms(f1)} | {ms(roc[-2:])} | {ms(f1[-2:])} | {r['threshold']:.4f} "
                       f"| {r['holdout']['roc_auc']:.4f} | {r['holdout']['f1']:.4f} |")
        first = next(iter(models.values()))
        floor = first["floor_f1_folds"].to_numpy()
        out.append(f"\nNo-model floor (always predict 1): CV F1 {ms(floor)} (last 2 folds {ms(floor[-2:])}), "
                   f"hold-out F1 {first['floor_holdout_f1']:.4f}")
    out += ["\n### Model chosen by the one_se rule\n",
            "| customer_weighting | selection.metric | chosen | why |", "|---|---|---|---|"]
    for weighting, models in results.items():
        for metric in ("roc_auc", "f1"):
            sel = select_model(list(models.values()), {**config["selection"], "metric": metric}, "classification", "x")
            f1 = models[sel["name"]]["holdout"]["f1"]
            out.append(f"| {str(weighting).lower()} | {metric} | **{sel['name']}** (hold-out F1 {f1:.4f}) "
                       f"| cut-off {sel['cutoff']:.4f}; best {sel['best']} {sel['best_score']:.4f} |")
    return "\n".join(out)


def run(args, config: dict) -> None:
    text = tables(measure(config, args.models), config)
    print(text)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Classification choice: measurement tables\n" + text + "\n", encoding="utf-8")
    print(f"\nTables written to {path}")
