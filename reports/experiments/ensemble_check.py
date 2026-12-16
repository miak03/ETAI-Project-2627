# Historical: ran against commit 273fd83; the ensemble option was removed from the pipeline afterwards (tested, not adopted).
"""Single model vs ensemble, compared fairly (reports/ENSEMBLE_CHECK.md). Everything runs from temporary configs under reports/_work/.

    python reports/experiments/ensemble_check.py run single      # `train` with model: "auto" (all candidates, one_se on F1)
    python reports/experiments/ensemble_check.py run ensemble    # `train` with model: "ensemble", threshold from out-of-fold probabilities ONLY
    python reports/experiments/ensemble_check.py analyse         # paired tests, hold-out numbers, Kaggle-row changes

`run` calls the real `train` function (src/commands/train.py) and only records what its assessment returns (hold-out probabilities,
per-fold scores, thresholds, timings); nothing in config.yaml, models/ or results/ is touched.
"""
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "experiments"))
from make_config import make
from src.config import load_config

WORK = ROOT / "reports" / "_work"
VARIANTS = {"single": [], "ensemble": ["model=ensemble", "ensemble.pool_holdout_threshold=false"],
            # the same comparison with 10 shorter date-gap folds (review round, A4)
            "single10": ["cv.n_splits=10"], "ensemble10": ["model=ensemble", "ensemble.pool_holdout_threshold=false", "cv.n_splits=10"]}


def run(variant: str, config_path=None) -> None:
    import src.commands.train as T
    from src.results import load_model
    config_path = config_path or make(f"ensemble_{variant}", VARIANTS[variant])
    config = load_config(str(config_path))
    records = {}
    original_candidate, original_ensemble = T.assess_classifier, T.assess_ensemble

    def record(name, original):
        def wrapped(ctx, *args, **kwargs):
            start = time.time()
            result = original(ctx, *args, **kwargs)
            result["_seconds"] = time.time() - start
            result["_holdout_prob"] = result["pipeline"].predict_proba(ctx["X_holdout"])[:, 1]       # fitted on the training part
            result["_pipeline_trainpart"] = copy.deepcopy(result["pipeline"])                         # (train() refits `pipeline` on every row afterwards)
            records[result["name"]] = result
            return result
        return wrapped

    T.assess_classifier, T.assess_ensemble = record("c", original_candidate), record("e", original_ensemble)
    start = time.time()
    T.train("classification", config)
    total = time.time() - start
    bundle = load_model(config["output"]["classifier_path"])
    keep = {k: v for k, v in records.items()}
    pickle.dump({"variant": variant, "config_path": str(config_path), "records": keep, "total_seconds": total, "chosen": bundle["model"],
                 "threshold": bundle["threshold"], "selection_table": bundle.get("selection_table")}, open(WORK / f"ensemble_check_{variant}.pkl", "wb"))
    print(f"\n[{variant}] done in {total / 60:.1f} min; chosen {bundle['model']}")


def analyse(single_tag: str = "single", ensemble_tag: str = "ensemble") -> None:
    from src.metrics import corrected_paired_test, customer_report, validation_train_ratio
    from src.experiment import setup_classification
    from src.predict import predict_purchases
    from src.data import load_data
    from src.results import load_model

    single = pickle.load(open(WORK / f"ensemble_check_{single_tag}.pkl", "rb"))
    ens = pickle.load(open(WORK / f"ensemble_check_{ensemble_tag}.pkl", "rb"))
    config = load_config(single["config_path"])
    ctx = setup_classification(config)
    y_hold = ctx["y_holdout"].to_numpy()
    top_n = config.get("evaluation", {}).get("top_customers", 10)
    ratio = validation_train_ratio(ctx["cv"])
    ms = lambda a: f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"

    print("=== STEP 1: single model, model: auto (one_se on CV F1) ===")
    print(single["selection_table"].to_string(index=False, float_format=lambda v: f"{v:.4f}") if single["selection_table"] is not None else "")
    winner = single["records"][single["chosen"]]
    for name, r in single["records"].items():
        print(f"  {name:24s} CV F1 {ms(r['fold_f1'])}  CV ROC-AUC {ms(r['fold_scores']['validation'])}  thr {r['threshold']:.4f}  hold-out F1 {r['holdout']['f1']:.4f} AUC {r['holdout']['roc_auc']:.4f}   [{r['_seconds'] / 60:.1f} min]")
    print(f"WINNER: {single['chosen']}")

    e = ens["records"]["ensemble"]
    print("\n=== STEP 2: ensemble (threshold from out-of-fold probabilities only) ===")
    print(f"  members {e['members']}")
    print(f"  CV F1 {ms(e['fold_f1'])} per fold {np.round(e['fold_f1'], 4).tolist()}")
    print(f"  CV ROC-AUC {ms(e['fold_scores']['validation'])} per fold {np.round(e['fold_scores']['validation'].to_numpy(), 4).tolist()}")
    print(f"  threshold (OOF only) {e['threshold']:.4f}; hold-out F1 {e['holdout']['f1']:.4f}  ROC-AUC {e['holdout']['roc_auc']:.4f}")
    pooled = e["thresholds"]["pooled with the hold-out"]
    pooled_f1 = f1_score(y_hold, (e["_holdout_prob"] >= pooled).astype(int))
    print(f"  REFERENCE ONLY (optimistic: the hold-out helped choose the threshold): pooled threshold {pooled:.4f} -> hold-out F1 {pooled_f1:.4f}")
    print("  thresholds:", {k: round(v, 4) for k, v in e["thresholds"].items()})
    print("  per-member (at their own thresholds, inside the ensemble run):")
    for line in e["report"].splitlines():
        if line.startswith(("logistic_regression ", "random_forest ", "hist_gradient_boosting ", "xgboost ", "ensemble (mean)")) and "CV" not in line:
            print("   ", line)

    print("\n=== STEP 3: paired comparison per fold (ensemble - single winner), same date-gap folds ===")
    rows = []
    for label, a, b in (("CV F1", e["fold_f1"], winner["fold_f1"]), ("CV ROC-AUC", e["fold_scores"]["validation"].to_numpy(), winner["fold_scores"]["validation"].to_numpy())):
        diff = np.asarray(a) - np.asarray(b)
        plain = stats.ttest_rel(a, b)
        corr = corrected_paired_test(a, b, ratio)
        rows.append({"metric": label, "ensemble": ms(a), "single": ms(b), "diff per fold": np.round(diff, 4).tolist(), "mean diff": diff.mean(), "std of diff": diff.std(ddof=1),
                     "ensemble wins": corr["wins"], "p paired t": plain.pvalue, "p corrected t": corr["p_value"]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== hold-out: customer-weighted ROC-AUC, precision, recall (each at its own out-of-fold threshold) ===")
    counts = ctx["counts"]
    hold_rows = []
    for label, r in ((f"single: {single['chosen']}", winner), ("ensemble", e)):
        prob, thr = r["_holdout_prob"], r["threshold"]
        cr = customer_report(y_hold, prob, thr, ctx["X_holdout"][config["data"]["customer_column"]], counts, top_n)
        pred = (prob >= thr).astype(int)
        hold_rows.append({"model": label, "threshold": thr, "F1": f1_score(y_hold, pred), "ROC-AUC": cr["roc_auc"], "weighted ROC-AUC": cr["roc_auc_weighted"], f"ROC-AUC w/o top{top_n}": cr[f"roc_auc_no_top{top_n}"],
                          "weighted F1": cr["f1_weighted"], "precision": precision_score(y_hold, pred), "recall": recall_score(y_hold, pred), "predicted returners": int(pred.sum()), "real returners": int(y_hold.sum()),
                          "n": len(y_hold)})
    print(pd.DataFrame(hold_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    pa, pb = winner["_holdout_prob"] >= winner["threshold"], e["_holdout_prob"] >= e["threshold"]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y_hold), len(y_hold))
        boot.append(f1_score(y_hold[i], pb[i]) - f1_score(y_hold[i], pa[i]))
    boot = np.array(boot)
    print(f"hold-out F1 difference (ensemble - single) {f1_score(y_hold, pb) - f1_score(y_hold, pa):+.4f}; paired bootstrap over purchases (2000 resamples, rows treated as independent, "
          f"so optimistic): sd {boot.std():.4f}, 95% interval [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}], ensemble better in {(boot > 0).mean():.0%} of resamples")

    print("\n=== Kaggle test rows: how many would change class if we switched ===")
    test = load_data(config["data"]["test_path"])
    preds = {}
    for label, run in (("single", single), ("ensemble", ens)):
        cfg = load_config(run["config_path"])
        bundle = load_model(cfg["output"]["classifier_path"])
        p = predict_purchases(test, cfg, bundle, None)
        p.to_csv(WORK / f"ensemble_check_{single_tag if label == 'single' else ensemble_tag}_test_predictions.csv", index=False)
        preds[label] = p
    target = config["data"]["target"]
    a, b = preds["single"][target].to_numpy(), preds["ensemble"][target].to_numpy()
    flips = a != b
    print(f"predicted returners: single {int(a.sum())}, ensemble {int(b.sum())}; rows that change class: {int(flips.sum())} of {len(a)} ({flips.mean():.1%}); "
          f"single 1 -> ensemble 0: {int(((a == 1) & (b == 0)).sum())}, single 0 -> ensemble 1: {int(((a == 0) & (b == 1)).sum())}")
    print(f"probability: mean |diff| {np.abs(preds['single']['probability'] - preds['ensemble']['probability']).mean():.4f}")

    print("\n=== STEP 4 (cost): training time ===")
    print(f"single (train, 5 candidates tuned + refit): {single['total_seconds'] / 60:.1f} min   ensemble (4 members tuned + refit): {ens['total_seconds'] / 60:.1f} min")
    for name, r in ens["records"].items():
        print("  ensemble assess:", name, f"{r['_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2])
    else:
        analyse(*sys.argv[2:])
