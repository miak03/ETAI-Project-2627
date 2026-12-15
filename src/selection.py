"""Automatic model choice: the "best" score, or the simplest model within one standard error / std of it."""
import numpy as np
import pandas as pd


def _scores(result: dict, key: str):
    """(fold scores, mean, std) of one model for the score `key`: "roc_auc" (the CV selection metric) or "f1"
    (CV F1 at the model's own out-of-fold F1-optimal threshold)."""
    folds = result["fold_f1"] if key == "f1" else result["fold_scores"]["validation"]
    folds = pd.Series(folds, dtype=float)
    return folds, float(folds.mean()), float(folds.std())


def _rolling(result: dict) -> dict:
    """The stricter rolling-threshold CV F1 (folds 2+), shown next to the CV F1; it never takes part in the choice."""
    if "fold_f1_rolling" not in result:
        return {}
    folds = pd.Series(result["fold_f1_rolling"], dtype=float)
    return {"cv_f1_rolling": float(folds.mean()), "cv_f1_rolling_std": float(folds.std())}


def select_model(results: list, selection_cfg: dict, task: str, metric: str) -> dict:
    """Pick the winner among assessed models (every score: higher is better).

    Classification is scored by selection.metric: "f1" (default; CV F1 at each model's own out-of-fold
    F1-optimal threshold, the Kaggle metric) or "roc_auc" (the CV selection metric). Tuning always
    optimises the CV selection metric; this only decides which tuned model is deployed. Regression ignores it.

    rule "best":    highest CV mean.
    rule "one_se":  the simplest model (config complexity_order, simplest first) whose CV mean is at least
                    best mean - std / sqrt(n_folds) of the best model: the one-standard-error rule
                    (Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, 2009, sec. 7.10).
    rule "one_std": same, with the wider cut-off best mean - std (a looser, more conservative-towards-simple rule).
    Models missing from the order count as the most complex.
    Returns the winner's name, the table (CV mean, std, in the cut-off, complexity rank) and a text.
    """
    rule = selection_cfg.get("rule", "one_se")
    if rule not in ("best", "one_se", "one_std"):
        raise ValueError(f"selection.rule must be 'best', 'one_se' or 'one_std', not {rule!r}")
    key = selection_cfg.get("metric", "f1") if task == "classification" else None
    if task == "classification":
        if key not in ("roc_auc", "f1"):
            raise ValueError(f"selection.metric must be 'roc_auc' or 'f1', not {key!r}")
        metric = key
    order = selection_cfg.get("complexity_order", {}).get(task, [])
    rank = lambda name: order.index(name) if name in order else len(order)

    score = (lambda r: _scores(r, key)[1:]) if key else (lambda r: (r["row"]["mean"], r["row"]["std"]))
    best = max(results, key=lambda r: score(r)[0])
    best_mean, best_std = score(best)
    n_folds = len(best["fold_scores"]["validation"])
    margin = {"best": 0.0, "one_se": best_std / np.sqrt(n_folds), "one_std": best_std}[rule]
    cutoff = best_mean - margin
    table = pd.DataFrame([{"model": r["name"], "cv_mean": score(r)[0], "cv_std": score(r)[1],
                           **({"cv_roc_auc": _scores(r, "roc_auc")[1], "cv_roc_auc_std": _scores(r, "roc_auc")[2],
                               "cv_f1": _scores(r, "f1")[1], "cv_f1_std": _scores(r, "f1")[2],
                               **_rolling(r)} if key else {}),
                           "within_cutoff": score(r)[0] >= cutoff, "complexity": rank(r["name"])}
                          for r in results]).sort_values("cv_mean", ascending=False).reset_index(drop=True)
    eligible = table[table.within_cutoff]
    chosen = eligible.sort_values(["complexity", "cv_mean"], ascending=[True, False]).iloc[0].model
    table["chosen"] = table.model == chosen

    if rule == "best":
        why = f"rule 'best': {chosen} has the highest CV {metric} ({best_mean:.4f})."
    elif chosen == best["name"]:
        why = (f"rule '{rule}': the best model ({chosen}) is also the simplest one within the cut-off "
               f"({cutoff:.4f}).")
    else:
        why = (f"rule '{rule}': {chosen} is the simplest model with CV {metric} >= {cutoff:.4f} "
               f"(best {best['name']} {best_mean:.4f} - {margin:.4f}"
               + (f" = its std {best_std:.4f} / sqrt({n_folds} folds))." if rule == "one_se" else ", its std)."))
    lines = [f"=== Model selection ({task}, {metric}, rule {rule}) ===",
             _table_text(table, key),
             f"best score {best_mean:.4f} ({best['name']}) · cut-off {cutoff:.4f} · chosen: {chosen}",
             why]
    return {"name": chosen, "rule": rule, "best": best["name"], "best_score": best_mean, "cutoff": cutoff,
            "table": table, "why": why, "text": "\n".join(lines)}


def _table_text(table: pd.DataFrame, key) -> str:
    fmt = lambda m, sd: table[m].map("{:.4f}".format) + " ± " + table[sd].map("{:.4f}".format)
    rolling = bool(key) and "cv_f1_rolling" in table
    shown = table.assign(**({"cv_roc_auc": fmt("cv_roc_auc", "cv_roc_auc_std"), "cv_f1": fmt("cv_f1", "cv_f1_std")}
                            if key else {"cv": fmt("cv_mean", "cv_std")}))
    if rolling:
        shown["cv_f1_rolling"] = fmt("cv_f1_rolling", "cv_f1_rolling_std")
    columns = ["model", "cv_roc_auc", "cv_f1"] + (["cv_f1_rolling"] if rolling else []) if key else ["model", "cv"]
    text = shown[columns + ["within_cutoff", "chosen"]].rename(columns={"cv_f1": "CV F1", "cv_f1_rolling": "CV F1 rolling"}).to_string(index=False)
    return text + ("\n(CV F1 rolling: folds 2+, each cut at the threshold of the earlier folds; for information, not used for the choice)" if rolling else "")
