"""Automatic model choice: the "best" score, or the simplest model within one standard error / std of it."""
import numpy as np
import pandas as pd


def select_model(results: list, selection_cfg: dict, task: str, metric: str) -> dict:
    """Pick the winner among assessed models (every score: higher is better).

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
    order = selection_cfg.get("complexity_order", {}).get(task, [])
    rank = lambda name: order.index(name) if name in order else len(order)

    best = max(results, key=lambda r: r["row"]["mean"])
    best_mean, best_std = best["row"]["mean"], best["row"]["std"]
    n_folds = len(best["fold_scores"]["validation"])
    margin = {"best": 0.0, "one_se": best_std / np.sqrt(n_folds), "one_std": best_std}[rule]
    cutoff = best_mean - margin
    table = pd.DataFrame([{"model": r["name"], "cv_mean": r["row"]["mean"], "cv_std": r["row"]["std"],
                           "within_cutoff": r["row"]["mean"] >= cutoff, "complexity": rank(r["name"])}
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
             table.assign(cv=lambda t: t.cv_mean.map("{:.4f}".format) + " ± " + t.cv_std.map("{:.4f}".format))
             [["model", "cv", "within_cutoff", "chosen"]].to_string(index=False),
             f"best score {best_mean:.4f} ({best['name']}) · cut-off {cutoff:.4f} · chosen: {chosen}",
             why]
    return {"name": chosen, "rule": rule, "best": best["name"], "best_score": best_mean, "cutoff": cutoff,
            "table": table, "why": why, "text": "\n".join(lines)}
