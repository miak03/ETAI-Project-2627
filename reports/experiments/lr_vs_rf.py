"""Logistic regression or random forest? (reports/LR_VS_RF.md)

    python reports/experiments/lr_vs_rf.py > reports/experiments/lr_vs_rf_output.txt

Both models are tuned exactly as `train` tunes them (config.yaml: 5 date-gap folds, 30 Optuna trials, seed 42); those hyperparameters are then
reused unchanged. The random forest goes through the real `train` with the classifier pinned, in a temporary config under reports/_work/lr_vs_rf/.
Nothing in models/, no Version file and no spend_predictions.csv is written; the only file outside reports/_work/ is the information-only
candidate results/ATI_Group_17_RF_candidate.csv.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "experiments"))
from make_config import make

import src.commands.train as T
from src.config import load_config
from src.data import load_data
from src.experiment import assess_classifier, setup_classification
from src.metrics import build_scorers, corrected_paired_test, cross_validate_pipeline, f1_threshold, fold_f1_at_threshold, rolling_fold_f1, validation_train_ratio
from src.predict import predict_purchases
from src.results import load_model

LR, RF = "logistic_regression", "random_forest"
CANDIDATE = ROOT / "results" / "ATI_Group_17_RF_candidate.csv"
SUBMITTED = ROOT / "results" / "ATI_Group_17_Version15.csv"
SEEDS, RESAMPLES = (0, 1, 2), 2000
quiet = lambda *a, **k: None


def table(rows) -> str:
    return pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}")


def cv_scores(pipeline, ctx) -> dict:
    """Per-fold F1 of an unfitted copy of `pipeline` on the folds of ctx: with the all-folds threshold and with the rolling one."""
    X, y, cv = ctx["X_train"], ctx["y_train"], ctx["cv"]
    _, oof = cross_validate_pipeline(clone(pipeline), X, y, cv, build_scorers(["roc_auc"]), "roc_auc")
    threshold = f1_threshold(y, oof)
    return {"normal": fold_f1_at_threshold(y, oof, cv, threshold), "rolling": rolling_fold_f1(y, oof, cv), "threshold": threshold}


def main() -> None:
    config = load_config(str(make("lr_vs_rf", [f"model={RF}"])))
    target, id_col, customer = config["data"]["target"], config["data"]["id_column"], config["data"]["customer_column"]

    # ---- the two tuned models (5 folds, as in `train`)
    records = {}
    original = T.assess_classifier

    def record(ctx, name, **kwargs):
        result = original(ctx, name, **kwargs)
        records[name] = {**result, "pipeline": copy.deepcopy(result["pipeline"])}     # fitted on the training part (train() refits it afterwards)
        return result

    T.assess_classifier = record
    real_stdout, sys.stdout = sys.stdout, sys.stderr                                  # the training log is not part of the output
    T.train("classification", config)
    ctx = setup_classification(config)
    records[LR] = assess_classifier(ctx, LR, log=quiet)
    sys.stdout = real_stdout

    ten = copy.deepcopy(config)
    ten["cv"]["n_splits"] = 10
    ctx10 = setup_classification(ten)
    assert np.array_equal(ctx["holdout_idx"], ctx10["holdout_idx"]) and np.array_equal(ctx["train_idx"], ctx10["train_idx"])

    print("=== Tuned models (5 date-gap folds, 30 trials, seed 42) ===")
    for name in (LR, RF):
        r = records[name]
        print(f"{name:20s} {r['best_params']}")
        print(f"{'':20s} 5-fold CV F1 {r['fold_f1'].mean():.4f}, threshold {r['threshold']:.4f}, hold-out F1 {r['holdout']['f1']:.4f}, ROC-AUC {r['holdout']['roc_auc']:.4f}")

    # ---- step 1
    scores = {name: cv_scores(records[name]["pipeline"], ctx10) for name in (LR, RF)}
    ratio = validation_train_ratio(ctx10["cv"])
    print("\n=== Step 1: 10 date-gap folds ===")
    for version, first in (("normal", 1), ("rolling", 2)):
        a, b = scores[RF][version], scores[LR][version]
        diff = a - b
        print(f"\n-- {version} threshold" + (" (fold 1 skipped)" if version == "rolling" else " (all out-of-fold probabilities)"))
        print(table([{"fold": i, "logistic regression": l, "random forest": r, "RF - LR": r - l} for i, (l, r) in enumerate(zip(b, a), start=first)]))
        stats_ = {LR: (b.mean(), b.std(ddof=1)), RF: (a.mean(), a.std(ddof=1))}
        for name in (LR, RF):
            print(f"{name:20s} mean {stats_[name][0]:.4f}  std {stats_[name][1]:.4f}")
        print(f"RF - LR: mean {diff.mean():+.4f}, RF wins {int((diff > 0).sum())} of {len(diff)} folds, paired t-test p = {stats.ttest_rel(a, b).pvalue:.3f} "
              f"(corrected for overlapping training rows, Nadeau-Bengio: p = {corrected_paired_test(a, b, ratio)['p_value']:.3f})")
        best = max(stats_, key=lambda k: stats_[k][0])
        cut = stats_[best][0] - stats_[best][1] / np.sqrt(len(diff))
        chosen = next(n for n in config["selection"]["complexity_order"]["classification"] if n in stats_ and stats_[n][0] >= cut)
        print(f"one_se: best {best}, cut-off {cut:.4f} -> picks {chosen}")

    # ---- step 2
    y = ctx["y_holdout"].to_numpy()
    pred = {name: (records[name]["pipeline"].predict_proba(ctx["X_holdout"])[:, 1] >= records[name]["threshold"]).astype(int) for name in (LR, RF)}
    month = pd.to_datetime(ctx["dates"].iloc[ctx["holdout_idx"]]).dt.to_period("M").to_numpy()
    rows = []
    for m in sorted(set(month)):
        at = month == m
        l, r = f1_score(y[at], pred[LR][at]), f1_score(y[at], pred[RF][at])
        rows.append({"month": str(m), "rows": int(at.sum()), "returned": float(y[at].mean()), "logistic regression": l, "random forest": r, "RF - LR": r - l})
    diff = np.array([row["RF - LR"] for row in rows])
    print("\n=== Step 2: month by month on the hold-out (both fitted once before it) ===")
    print(table(rows))
    print(f"RF - LR over {len(diff)} months: mean {diff.mean():+.4f}; RF wins {int((diff > 0).sum())}, LR wins {int((diff < 0).sum())}, ties {int((diff == 0).sum())}; "
          f"paired t-test p = {stats.ttest_rel([row['random forest'] for row in rows], [row['logistic regression'] for row in rows]).pvalue:.3f}")

    # ---- step 3
    ids = ctx["X_holdout"][customer].to_numpy()
    groups = list(pd.Series(np.arange(len(ids))).groupby(ids, dropna=False).indices.values())
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(RESAMPLES):
        at = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot.append(f1_score(y[at], pred[RF][at]) - f1_score(y[at], pred[LR][at]))
    boot = np.array(boot)
    print(f"\n=== Step 3: bootstrap over hold-out customers ({len(groups)} customers, {len(y)} rows, {RESAMPLES} resamples) ===")
    print(f"hold-out F1: logistic regression {f1_score(y, pred[LR]):.4f}, random forest {f1_score(y, pred[RF]):.4f}, difference {f1_score(y, pred[RF]) - f1_score(y, pred[LR]):+.5f}")
    print(f"bootstrap of RF - LR: mean {boot.mean():+.4f}, 95% interval [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}], RF higher in {(boot > 0).mean():.0%} of resamples")

    # ---- step 4
    rows = []
    for seed in (*SEEDS, 42):
        pipeline = clone(records[RF]["pipeline"]).set_params(model__random_state=seed)
        ten_scores, five = cv_scores(pipeline, ctx10), cv_scores(pipeline, ctx)
        fitted = clone(pipeline).fit(ctx["X_train"], ctx["y_train"])
        p = fitted.predict_proba(ctx["X_holdout"])[:, 1]
        rows.append({"forest seed": f"{seed}" + (" (config)" if seed == 42 else ""), "10-fold CV F1": ten_scores["normal"].mean(), "10-fold rolling": ten_scores["rolling"].mean(),
                     "minus LR (normal)": ten_scores["normal"].mean() - scores[LR]["normal"].mean(), "minus LR (rolling)": ten_scores["rolling"].mean() - scores[LR]["rolling"].mean(),
                     "threshold": five["threshold"], "hold-out F1": f1_score(y, p >= five["threshold"])})
    print("\n=== Step 4: random forest with other seeds (same tuned hyperparameters) ===")
    print(table(rows))
    print(f"logistic regression, for comparison: 10-fold CV F1 {scores[LR]['normal'].mean():.4f}, rolling {scores[LR]['rolling'].mean():.4f}, hold-out F1 {records[LR]['holdout']['f1']:.4f}")

    # ---- step 6: the information-only candidate
    bundle = load_model(config["output"]["classifier_path"])
    candidate = predict_purchases(load_data(config["data"]["test_path"]), config, bundle, None)[[id_col, target]]
    candidate.to_csv(CANDIDATE, index=False)
    submitted = pd.read_csv(SUBMITTED)
    assert (submitted[id_col].to_numpy() == candidate[id_col].to_numpy()).all()
    a, b = submitted[target].to_numpy(), candidate[target].to_numpy()
    print(f"\n=== Kaggle candidate (information only): {CANDIDATE.relative_to(ROOT)} ===")
    print(f"random forest bundle: {config['output']['classifier_path'].replace(str(ROOT) + '/', '')} (threshold {bundle['threshold']:.4f})")
    print(f"rows that differ from {SUBMITTED.name}: {int((a != b).sum())} of {len(a)} ({(a != b).mean():.1%}); Version15 1 -> candidate 0: {int(((a == 1) & (b == 0)).sum())}, "
          f"0 -> 1: {int(((a == 0) & (b == 1)).sum())}")
    print(f"predicted returners: Version15 {int(a.sum())}, candidate {int(b.sum())}")


if __name__ == "__main__":
    main()
