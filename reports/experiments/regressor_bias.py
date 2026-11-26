"""Task F: four ways to correct the regressor's bias, all estimated on out-of-fold predictions of the date-gap CV folds only.

    python reports/experiments/regressor_bias.py            # tunes the 5 regressors twice (log target, raw target), ~10 min; cached in reports/_work/

versions: (a) none (plain expm1), (b) Duan smearing, (c) ratio sum(real)/sum(predicted), (d) every candidate trained on the raw spend.
Every candidate gets every version during model selection; the hold-out is only used to report.
"""
import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import bias_correction as bc
from src.config import load_config
from src.commands.evaluate import build_report, hold_out_predictions
from src.evaluate import corrected_paired_test, regression_metrics, validation_train_ratio
from src.experiment import assess_regressor, setup_regression
from src.results import load_model
from src.selection import select_model

CACHE = ROOT / "reports" / "_work" / "regressor_bias.pkl"
VERSIONS = {"a": ("none", True), "b": ("smearing", True), "c": ("ratio", True), "d": ("none", False)}     # (method, log target)
NAMES = {"a": "(a) none, log target", "b": "(b) Duan smearing", "c": "(c) ratio correction", "d": "(d) raw-spend target"}


def compute(config):
    quiet = lambda *a, **k: None
    out = {}
    for label, cfg in (("log", config), ("raw", None)):
        if cfg is None:
            cfg = copy.deepcopy(config)
            cfg["regression"]["log_target"] = False
        ctx = setup_regression(cfg)
        out[label] = {"ctx": ctx, "results": {}}
        for m in cfg["regression"]["models"]:
            print(f"[{label} target] assessing {m['name']} ...", flush=True)
            out[label]["results"][m["name"]] = assess_regressor(ctx, m["name"], log=quiet)
    return out


def deciles(real, pred):
    d = pd.qcut(pd.Series(real).rank(method="first"), 10, labels=False).to_numpy()
    return pd.DataFrame({"decile": range(1, 11), "mean_real": [real[d == i].mean() for i in range(10)],
                         "mean_predicted": [pred[d == i].mean() for i in range(10)]}).assign(
        ratio=lambda t: t.mean_predicted / t.mean_real * 100)


def main():
    config = load_config("config.yaml")
    if CACHE.exists():
        data = pickle.load(open(CACHE, "rb"))
    else:
        data = compute(config)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(data, open(CACHE, "wb"))
    cfg_reg = config["regression"]
    metrics, selection = cfg_reg["metrics"], cfg_reg["selection_metric"]
    classifier = load_model(config["output"]["classifier_path"])
    ctx_log, ctx_raw = data["log"]["ctx"], data["raw"]["ctx"]
    ratio = validation_train_ratio(ctx_log["cv"])

    # ---- per version, per candidate: CV fold scores (corrected with factors from the other folds), factor, hold-out
    table = {}
    for v, (method, log_target) in VERSIONS.items():
        ctx, results = (ctx_log, data["log"]["results"]) if log_target else (ctx_raw, data["raw"]["results"])
        y_train = ctx["y_train"].to_numpy(dtype=float)
        y_hold = ctx["y_holdout"].to_numpy(dtype=float)
        table[v] = {}
        for name, r in results.items():
            folds = bc.fold_metrics(method, r["oof"], y_train, ctx["cv"], metrics, log_target)
            factor = bc.estimate_factor(method, y_train, r["oof"], log_target)
            hold_pred = bc.to_eur(r["pipeline"].predict(ctx["X_holdout"]), method, factor, log_target)
            oof_eur = bc.crossfit_eur(method, r["oof"], y_train, ctx["cv"], log_target)
            ok = ~np.isnan(oof_eur)
            table[v][name] = {"folds": folds, "factor": factor, "hold": regression_metrics(y_hold, hold_pred), "hold_pred": hold_pred, "y_hold": y_hold,
                              "cv_mean_pred": float(oof_eur[ok].mean()), "cv_mean_real": float(y_train[ok].mean()),
                              "hold_mean_pred": float(hold_pred.mean()), "hold_mean_real": float(y_hold.mean()), "result": r, "method": method, "log_target": log_target}

    # ---- model selection (one_se) per version
    print("=== model selection with each version (one_se on CV RMSE, every candidate corrected the same way) ===")
    chosen = {}
    for v in VERSIONS:
        fake = []
        for name, t in table[v].items():
            r = copy.copy(t["result"])
            r["fold_scores"] = pd.DataFrame({"validation": t["folds"][selection]})
            r["row"] = {**r["row"], "mean": float(t["folds"][selection].mean()), "std": float(t["folds"][selection].std(ddof=1))}
            fake.append(r)
        sel = select_model(fake, config["selection"], "regression", selection)
        chosen[v] = sel["name"]
        print(f"\n{NAMES[v]}: chosen {sel['name']}\n{sel['text']}")

    # ---- the numbers per version: chosen model and linear regression
    def summary(v, name):
        t = table[v][name]
        f = t["folds"]
        return {"version": NAMES[v], "model": name, "factor": t["factor"],
                "CV RMSE": f"{-f['neg_rmse_eur'].mean():.1f} ± {f['neg_rmse_eur'].std(ddof=1):.1f}", "CV MAE": f"{-f['neg_mae_eur'].mean():.1f} ± {f['neg_mae_eur'].std(ddof=1):.1f}",
                "CV R2": f"{f['r2_eur'].mean():.3f} ± {f['r2_eur'].std(ddof=1):.3f}", "CV mean pred / real": f"{t['cv_mean_pred']:.0f} / {t['cv_mean_real']:.0f} ({t['cv_mean_pred'] / t['cv_mean_real'] * 100:.0f}%)",
                "hold-out RMSE": t["hold"]["rmse"], "hold-out MAE": t["hold"]["mae"], "hold-out R2": t["hold"]["r2"],
                "hold-out mean pred / real": f"{t['hold_mean_pred']:.0f} / {t['hold_mean_real']:.0f} ({t['hold_mean_pred'] / t['hold_mean_real'] * 100:.0f}%)"}
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    print("\n=== regression-only numbers, CHOSEN model of each version ===")
    print(pd.DataFrame([summary(v, chosen[v]) for v in VERSIONS]).to_string(index=False, float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"))
    print("\n=== regression-only numbers, linear_regression under each version ===")
    print(pd.DataFrame([summary(v, "linear_regression") for v in VERSIONS]).to_string(index=False, float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"))
    print("\n=== all candidates: CV RMSE (mean) by version ===")
    allc = pd.DataFrame({NAMES[v]: {n: -t["folds"][selection].mean() for n, t in table[v].items()} for v in VERSIONS})
    print(allc.round(1).to_string())

    # ---- deciles of real spend on the regression hold-out (chosen model of each version)
    print("\n=== deciles of real spend among hold-out returners (regression hold-out), chosen model of each version: predicted / real % ===")
    dec = None
    for v in VERSIONS:
        t = table[v][chosen[v]]
        d = deciles(t["y_hold"], t["hold_pred"])
        dec = d[["decile", "mean_real"]] if dec is None else dec
        dec[f"{v}: mean pred"] = d.mean_predicted.round(0); dec[f"{v}: %"] = d.ratio.round(0)
    print(dec.round(0).to_string(index=False))
    print("top 10% alone (predicted / real):", {v: f"{deciles(table[v][chosen[v]]['y_hold'], table[v][chosen[v]]['hold_pred']).ratio.iloc[9]:.0f}%" for v in VERSIONS})

    # ---- paired comparison of per-fold RMSE vs (a)
    print("\n=== paired per-fold CV RMSE vs (a) (chosen model of each version; and linear_regression) ===")
    rows = []
    for label, pick in (("chosen model", lambda v: chosen[v]), ("linear_regression", lambda v: "linear_regression")):
        base = -table["a"][pick("a")]["folds"][selection]
        for v in "bcd":
            other = -table[v][pick(v)]["folds"][selection]
            diff = other - base
            plain = stats.ttest_rel(other, base)
            corr = corrected_paired_test(base, other, ratio)    # positive mean_diff = (a) has the larger RMSE
            rows.append({"compare": f"{label}: {NAMES[v]} - (a)", "models": f"{pick(v)} vs {pick('a')}", "RMSE diff per fold": np.round(diff, 1).tolist(), "mean diff": diff.mean(),
                         "plain paired t p": plain.pvalue, "corrected t p": corr["p_value"], "worse": bool(diff.mean() > 0)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- sensitivity: factor from PAST folds only (folds 2-5), linear regression
    print("\n=== sensitivity: factor from the earlier folds only (linear_regression, folds 2-5) ===")
    t = table["a"]["linear_regression"]["result"]
    y_train = ctx_log["y_train"].to_numpy(dtype=float)
    for method in ("none", "smearing", "ratio"):
        err = []
        for k in range(1, len(ctx_log["cv"])):
            past = np.concatenate([va for _, va in ctx_log["cv"][:k]])
            va = ctx_log["cv"][k][1]
            f = bc.estimate_factor(method, y_train[past], t["oof"][past], True)
            e = bc.to_eur(t["oof"][va], method, f, True) - y_train[va]
            err.append(np.sqrt(np.mean(e ** 2)))
        print(f"{method:9s} factor on the last fold's past: {f:.3f}  RMSE per fold 2-5 {np.round(err, 1).tolist()} mean {np.mean(err):.1f}")

    # ---- is there drift? mean real spend of the returners in the training part vs the validation part of each fold (regression CV)
    print("\n=== mean real spend (EUR) of returners: training part vs validation part of each CV fold, and train part vs hold-out ===")
    for k, (tr, va) in enumerate(ctx_log["cv"], start=1):
        print(f"fold {k}: train {y_train[tr].mean():.0f}  validation {y_train[va].mean():.0f}  ({y_train[va].mean() / y_train[tr].mean() * 100 - 100:+.0f}%)")
    y_hold_all = ctx_log["y_holdout"].to_numpy(dtype=float)
    print(f"training part {y_train.mean():.0f}  hold-out {y_hold_all.mean():.0f}  ({y_hold_all.mean() / y_train.mean() * 100 - 100:+.0f}%); log1p scale: {np.log1p(y_train).mean():.3f} vs {np.log1p(y_hold_all).mean():.3f}")

    # ---- the combined official output on the classification hold-out (evaluate-style), per version
    print("\n=== combined official output (spend if predicted to return, else 0) on the locked hold-out, deployed classifier ===")
    rows = []
    for v in VERSIONS:
        for name in sorted({chosen[v], "linear_regression"}):
            t = table[v][name]
            bundle = {"pipeline": t["result"]["pipeline"], "log_target": t["log_target"], "bias_correction": t["method"], "bias_factor": t["factor"]}
            r = hold_out_predictions(config, classifier, bundle)
            tab, split, info = build_report(r, classifier)
            o = tab.iloc[0]
            v2 = tab.iloc[2]
            rows.append({"version": NAMES[v], "model": name + (" (chosen)" if name == chosen[v] else ""), "RMSE": o.rmse, "MAE": o.mae, "predicted": o.total_predicted, "real": o.total_real,
                         "revenue error %": o["revenue_error_%"], "regressor share of squared error": info["regressor_share"] * 100,
                         "v2 RMSE": v2.rmse, "v2 revenue error %": v2["revenue_error_%"],
                         "predicted returners": info["predicted_returners"], "real returners": info["returners"]})
            print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.1f}"))


if __name__ == "__main__":
    main()
