# Historical: ran against commit 273fd83; the ensemble option was removed from the pipeline afterwards (tested, not adopted).
"""Can the ensemble be explained by averaging the four members' SHAP values on the PROBABILITY scale? (prototype, nothing in src/ uses it)

    python reports/experiments/ensemble_shap_feasibility.py

For 20 hold-out rows and the members fitted on the training part (from the ensemble run of ensemble_check.py): one explainer per
member with probability-scale output, the members' SHAP values averaged by original column, and the additivity check
mean(base values) + sum(mean SHAP values) = ensemble probability. Reports the maximum error per member and for the ensemble, and the time.
"""
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.experiment import setup_classification
from src.explain import feature_names, transform

WORK = ROOT / "reports" / "_work"


def probability_explainer(name, model, background_Z, method):
    """(callable Z -> (values (n, f), base (n,)), description) of a member's probability-scale SHAP values."""
    masker = shap.maskers.Independent(background_Z, max_samples=len(background_Z))
    if name == "xgboost":
        ex = shap.TreeExplainer(model, data=background_Z, feature_perturbation="interventional", model_output="probability")
        return (lambda Z: (np.asarray(ex.shap_values(Z, check_additivity=False)), np.full(len(Z), float(np.ravel(ex.expected_value)[0])))), \
            "TreeExplainer(interventional, model_output='probability'): exact tree SHAP on the probability"
    if name == "random_forest":
        ex = shap.Explainer(model, masker)

        def fn(Z):
            r = ex(Z, check_additivity=False)
            v, b = np.asarray(r.values), np.asarray(r.base_values)
            return (v[:, :, 1], b[:, 1]) if v.ndim == 3 else (v, b)
        return fn, "TreeExplainer(interventional); a random forest's output is the probability itself"
    f = lambda Z: model.predict_proba(Z)[:, 1]
    if name == "logistic_regression" and method == "rescaled":
        lin = shap.Explainer(model, masker)
        p_bg = float(f(background_Z).mean())

        def fn(Z):
            r = lin(Z)
            phi_logit = np.asarray(r.values)
            if phi_logit.ndim == 3:
                phi_logit = phi_logit[:, :, 1]
            total = phi_logit.sum(1, keepdims=True)
            scale = (f(Z)[:, None] - p_bg) / np.where(np.abs(total) < 1e-9, np.nan, total)
            return phi_logit * np.nan_to_num(scale), np.full(len(Z), p_bg)
        return fn, "log-odds LinearExplainer, each value rescaled by (p - p0) / (z - z0) (additive by construction, not exact Shapley)"
    explainer = shap.explainers.Permutation(f, masker)

    def fn(Z):
        r = explainer(Z, max_evals=1000, silent=True)
        return np.asarray(r.values), np.asarray(r.base_values)
    return fn, "PermutationExplainer on predict_proba (probability scale; additive by construction, Shapley values estimated)"


def main():
    ens = pickle.load(open(WORK / "ensemble_check_ensemble.pkl", "rb"))
    config = load_config(ens["config_path"])
    ctx = setup_classification(config)
    ensemble = ens["records"]["ensemble"]["_pipeline_trainpart"]          # the members fitted on the training part
    X_bg = ctx["X_train"].sample(n=200, random_state=config["explain"]["seed"])
    rows = np.linspace(0, len(ctx["X_holdout"]) - 1, 20).round().astype(int)
    X = ctx["X_holdout"].iloc[rows]
    ens_prob = ensemble.predict_proba(X)[:, 1]
    print(f"{len(X)} hold-out rows (evenly spaced), background {len(X_bg)} training rows, members: {[n for n, _ in ensemble.members]}\n")

    results = {}
    for method in ("permutation", "rescaled"):
        members_values, bases, lines, seconds = [], [], [], 0.0
        for name, pipe in ensemble.members:
            if method == "rescaled" and name != "logistic_regression":
                continue
            names = feature_names(pipe)
            Z_bg, Z = transform(pipe, X_bg), transform(pipe, X)
            fn, how = probability_explainer(name, pipe.named_steps["model"], Z_bg, method)
            start = time.time()
            values, base = fn(Z)
            took = time.time() - start
            p_member = pipe.predict_proba(X)[:, 1]
            err = np.abs(base + values.sum(1) - p_member)
            lines.append({"member": name, "method": how, "features": len(names), "seconds (20 rows)": took, "max additivity error": err.max(), "mean base (prob)": float(np.mean(base))})
            members_values.append(pd.DataFrame(values, columns=names, index=range(len(X))))
            bases.append(base)
            seconds += took
        results[method] = (lines, members_values, bases)
        print(f"--- logistic regression via '{method}' ---" if method == "rescaled" else "--- all members, probability scale ---")
        print(pd.DataFrame(lines).to_string(index=False, float_format=lambda v: f"{v:.4g}"), "\n")

    # the ensemble: logistic regression with each of the two methods
    for lr_method in ("permutation", "rescaled"):
        lines, vals, bases = results["permutation"]
        vals, bases = list(vals), list(bases)
        if lr_method == "rescaled":
            _, lr_vals, lr_bases = results["rescaled"]
            vals[0], bases[0] = lr_vals[0], lr_bases[0]                       # logistic_regression is the first member
        union = sorted(set().union(*[set(v.columns) for v in vals]))
        mean_values = sum(v.reindex(columns=union, fill_value=0.0) for v in vals) / len(vals)
        mean_base = np.mean(bases, axis=0)
        err = np.abs(mean_base + mean_values.sum(1).to_numpy() - ens_prob)
        print(f"ENSEMBLE (logistic regression explained by '{lr_method}'): {len(union)} original columns carry attributions; "
              f"max |mean base + sum(mean SHAP) - ensemble probability| = {err.max():.2e} (mean {err.mean():.2e}) over {len(X)} rows")
        top = mean_values.abs().mean().sort_values(ascending=False).head(8)
        print("   top averaged features (mean |SHAP|, probability points):", {k: round(float(v), 4) for k, v in top.items()})
    total = sum(l["seconds (20 rows)"] for l in results["permutation"][0])
    print(f"\nSHAP time for the four members on 20 rows: {total:.1f} s (logistic regression via permutation); the explain command explains 986 test rows "
          f"(and the hold-out refit: 1,300 more), so about {total / 20 * 986 / 60:.1f} min for the test rows alone")
    for l in results["permutation"][0]:
        print(f"   {l['member']:24s} {l['seconds (20 rows)']:.2f} s / 20 rows -> {l['seconds (20 rows)'] / 20 * 986:.0f} s for 986 rows")


if __name__ == "__main__":
    main()
