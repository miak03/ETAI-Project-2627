"""
calibration: how well calibrated the classifier's probabilities are, before and after calibrating them.

    python main.py calibration

For the saved classifier's tuned pipeline, refit on the training part only: the reliability plot (predicted
probability vs observed return rate, 10 bins) and the Brier score on the hold-out, raw and with each
calibration method (sigmoid, isotonic; calibrator fitted on the date-gap out-of-fold probabilities of the
training part), plus honest cross-fitted CV Brier and CV F1. Writes reports/calibration/ (plot + tables).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.calibration import ProbabilityCalibrator, calibration_scores, crossfit_calibrated, reliability_table
from src.commands.explain import ensure_models
from src.evaluate import build_scorers, cross_validate_pipeline, f1_threshold, fold_f1_at_threshold
from src.experiment import setup_classification
from src.results import load_model

METHODS = ["none", "sigmoid", "isotonic"]


def add_arguments(parser) -> None:
    parser.add_argument("--out", default="reports/calibration", help="folder for the plot and the tables")


def measure(config: dict, bundle: dict) -> dict:
    """Raw / sigmoid / isotonic scores on the hold-out and in CV, for the pipeline refit on the training part."""
    ctx = setup_classification(config)
    X_train, y_train, X_hold, y_hold, cv = ctx["X_train"], ctx["y_train"], ctx["X_holdout"], ctx["y_holdout"], ctx["cv"]
    pipeline = clone(bundle["pipeline"])
    _, oof = cross_validate_pipeline(pipeline, X_train, y_train, cv, build_scorers(["roc_auc"]), "roc_auc")
    pipeline.fit(X_train, y_train)
    raw_hold = pipeline.predict_proba(X_hold)[:, 1]
    y_t, y_h = y_train.to_numpy(), y_hold.to_numpy()
    valid = ~np.isnan(oof)

    out = {"hold_y": y_h, "base_rate_train": float(y_t.mean()), "base_rate_holdout": float(y_h.mean()), "methods": {}}
    for method in METHODS:
        if method == "none":
            hold_p, cv_p = raw_hold, oof.copy()
            cv_p[cv[0][1]] = np.nan      # compare on the same rows as the cross-fitted ones (folds 2..)
        else:
            hold_p = ProbabilityCalibrator(method).fit(oof[valid], y_t[valid]).predict(raw_hold)
            cv_p = crossfit_calibrated(oof, y_t, cv, method)
        rows = ~np.isnan(cv_p)
        thr = f1_threshold(y_t[rows], cv_p[rows])
        cv_f1 = np.array([f1_score(y_t[va], (cv_p[va] >= thr).astype(int)) for _, va in cv[1:]])
        out["methods"][method] = {
            "hold_p": hold_p, "holdout": calibration_scores(y_h, hold_p), "cv": calibration_scores(y_t[rows], cv_p[rows]),
            "cv_f1_mean": float(cv_f1.mean()), "cv_f1_std": float(cv_f1.std(ddof=1)), "threshold": thr,
            "holdout_f1": float(f1_score(y_h, (hold_p >= thr).astype(int))),
            "table": reliability_table(y_h, hold_p)}
    return out


def plot(result: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"none": "#d6336c", "sigmoid": "#1c7ed6", "isotonic": "#2f9e44"}
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    for method, m in result["methods"].items():
        t = m["table"].dropna()
        axes[0].plot(t.mean_predicted, t.observed_rate, "o-", color=colors[method],
                     label=f"{'raw' if method == 'none' else method} (Brier {m['holdout']['brier']:.4f})")
    axes[0].set(xlabel="mean predicted probability (10 bins)", ylabel="observed return rate", xlim=(0, 1), ylim=(0, 1),
                title="Reliability on the hold-out (pipeline refit on the training part)")
    axes[0].legend(loc="upper left", fontsize=8)
    for method, m in result["methods"].items():
        axes[1].hist(m["hold_p"], bins=20, range=(0, 1), histtype="step", color=colors[method], lw=1.6,
                     label="raw" if method == "none" else method)
    axes[1].set(xlabel="predicted probability", ylabel="hold-out purchases", title="Distribution of the probabilities")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def summary_text(result: dict) -> str:
    rows = []
    for method, m in result["methods"].items():
        rows.append({"method": "raw" if method == "none" else method, "hold-out Brier": m["holdout"]["brier"],
                     "hold-out ECE": m["holdout"]["ece"], "hold-out log-loss": m["holdout"]["log_loss"],
                     "mean predicted (hold-out)": m["holdout"]["mean_predicted"],
                     "CV Brier (folds 2-5)": m["cv"]["brier"], "CV ECE": m["cv"]["ece"],
                     "CV F1 (folds 2-5, own threshold)": f"{m['cv_f1_mean']:.4f} ± {m['cv_f1_std']:.4f}",
                     "threshold": m["threshold"], "hold-out F1": m["holdout_f1"]})
    frame = pd.DataFrame(rows)
    text = [f"Observed return rate: training part {result['base_rate_train']:.3f}, hold-out {result['base_rate_holdout']:.3f}.\n",
            frame.to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    for method, m in result["methods"].items():
        text += [f"\nReliability table, {'raw' if method == 'none' else method} (hold-out):",
                 m["table"].to_string(index=False, float_format=lambda v: f"{v:.3f}")]
    return "\n".join(text)


def run(args, config: dict) -> None:
    ensure_models(config)
    bundle = load_model(config["output"]["classifier_path"])
    result = measure(config, bundle)
    out = Path(args.out)
    plot(result, out / "reliability.png")
    text = summary_text(result)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nPlot and tables written to {out}/")
