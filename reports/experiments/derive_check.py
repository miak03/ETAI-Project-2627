"""Task A: compare the full training with derive_columns on vs off (models in reports/_work/derive_on and derive_off).

    python reports/experiments/make_config.py derive_on
    python reports/experiments/make_config.py derive_off "data.derive_columns=[]"
    python main.py train --config reports/_work/derive_on/config.yaml     # and the same for derive_off
    python reports/experiments/derive_check.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.data import load_data
from src.evaluate import corrected_paired_test, validation_train_ratio
from src.experiment import setup_classification
from src.predict import predict_purchases
from src.preprocessing import clean_data


def load(name):
    work = ROOT / "reports" / "_work" / name
    config = load_config(str(work / "config.yaml"))
    return config, joblib.load(work / "classifier.joblib"), joblib.load(work / "regressor.joblib")


def ms(a):
    a = np.asarray(a, dtype=float)
    return f"{a.mean():.4f} ± {a.std(ddof=1):.4f}"


def main():
    (cfg_on, clf_on, reg_on), (cfg_off, clf_off, reg_off) = load("derive_on"), load("derive_off")
    print("derive_columns rules on / off:", len(cfg_on["data"]["derive_columns"]), len(cfg_off["data"]["derive_columns"]))
    for label, clf, reg in (("ON ", clf_on, reg_on), ("OFF", clf_off, reg_off)):
        print(f"\n--- derive {label} ---")
        print(f"classifier {clf['model']}  threshold {clf['threshold']:.4f}  rule {clf['selection_rule']}")
        h = clf["holdout"]; print(f"  hold-out F1 {h['f1']:.4f}  ROC-AUC {h['roc_auc']:.4f}  AP {h['average_precision']:.4f}  balanced acc {h['balanced_accuracy']:.4f}")
        folds = clf["cv_fold_scores"][clf["model"]]
        print(f"  CV F1 per fold {np.round(folds['f1'], 4).tolist()}  mean ± std {ms(folds['f1'])};  CV ROC-AUC {ms(folds['selection_metric'])}")
        print(clf["selection_table"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        h = reg["holdout"]; print(f"regressor {reg['model']}  hold-out RMSE {h['rmse']:.2f}  MAE {h['mae']:.2f}  R2 {h['r2']:.4f}")
        print(f"  CV RMSE (selection metric, neg) per fold {np.round(reg['cv_fold_scores'][reg['model']]['selection_metric'], 1).tolist()}")
        print(reg["selection_table"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---- paired comparison of the per-fold F1, same model in both runs (and the chosen models if they differ)
    ratio = validation_train_ratio(setup_classification(cfg_on)["cv"])
    print("\n=== paired per-fold F1, derive on vs off (same date-gap folds) ===")
    shared = [m for m in clf_on["cv_fold_scores"] if m in clf_off["cv_fold_scores"]]
    rows = []
    for m in shared + ([f"chosen: {clf_on['model']} (on) vs {clf_off['model']} (off)"] if clf_on["model"] != clf_off["model"] else []):
        a = clf_on["cv_fold_scores"][clf_on["model"] if m.startswith("chosen") else m]["f1"]
        b = clf_off["cv_fold_scores"][clf_off["model"] if m.startswith("chosen") else m]["f1"]
        diff = np.asarray(a) - np.asarray(b)
        t = corrected_paired_test(a, b, ratio)
        plain = stats.ttest_rel(a, b)
        rows.append({"model": m, "on": ms(a), "off": ms(b), "diff_per_fold": np.round(diff, 4).tolist(), "mean_diff": diff.mean(),
                     "on_wins": t["wins"], "corrected_t_p": t["p_value"], "plain_paired_t_p": plain.pvalue})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"validation/train ratio for the corrected test: {ratio:.3f}")

    # ---- Kaggle test rows
    test = load_data(cfg_on["data"]["test_path"])
    p_on = predict_purchases(test, cfg_on, clf_on, reg_on)
    p_off = predict_purchases(test, cfg_off, clf_off, reg_off)
    target = cfg_on["data"]["target"]
    spend = cfg_on["regression"]["target"]
    flips = p_on[target].to_numpy() != p_off[target].to_numpy()
    st = {}; clean_data(test, cfg_on["data"], drop_blank_rows=False, stats=st)
    cleaned_on = clean_data(test, cfg_on["data"], drop_blank_rows=False)
    cleaned_off = clean_data(test, cfg_off["data"], drop_blank_rows=False)
    cols = sorted({r["column"] for r in cfg_on["data"]["derive_columns"]})
    touched = ((cleaned_on[cols].fillna(-1e18) != cleaned_off[cols].fillna(-1e18)).any(axis=1)).to_numpy()
    print(f"\ntest rows: {len(test)}; rows with at least one derived value: {int(touched.sum())}")
    print(f"predicted returners  on {int(p_on[target].sum())}  off {int(p_off[target].sum())}")
    print(f"rows whose predicted class changes between on and off: {int(flips.sum())} (of which among rows with a derived value: {int((flips & touched).sum())})")
    print(f"   on->off: 1->0 {int(((p_on[target] == 1) & (p_off[target] == 0)).sum())}, 0->1 {int(((p_on[target] == 0) & (p_off[target] == 1)).sum())}")
    both = (p_on[target] == 1) & (p_off[target] == 1)
    d = (p_on.loc[both, spend] - p_off.loc[both, spend]).abs()
    print(f"spend predictions of rows predicted to return in both: mean |diff| {d.mean():.1f} EUR, max {d.max():.1f}")
    print(f"probability: mean |diff| {np.abs(p_on['probability'] - p_off['probability']).mean():.4f}, max {np.abs(p_on['probability'] - p_off['probability']).max():.4f}; "
          f"rows with a derived value: mean |diff| {np.abs(p_on['probability'] - p_off['probability'])[touched].mean():.4f}")


if __name__ == "__main__":
    main()


def direct_effect():
    """Isolate the recovered values: the SAME deployed (derive on) models, scoring the test rows cleaned with derive on vs off."""
    cfg_on, clf_on, reg_on = load("derive_on")
    cfg_off, _, _ = load("derive_off")
    test = load_data(cfg_on["data"]["test_path"])
    a = predict_purchases(test, cfg_on, clf_on, reg_on)
    b = predict_purchases(test, cfg_off, clf_on, reg_on)
    target = cfg_on["data"]["target"]
    flips = a[target].to_numpy() != b[target].to_numpy()
    diff = np.abs(a["probability"] - b["probability"])
    print(f"\n=== same models, test rows cleaned with derive on vs off ===\nrows whose class changes: {int(flips.sum())}; "
          f"rows whose probability changes at all: {int((diff > 1e-12).sum())}; mean |diff| over those {diff[diff > 1e-12].mean():.4f}; max {diff.max():.4f}")
    st = {}
    train = load_data(cfg_on["data"]["path"])
    clean_data(train, cfg_on["data"], stats=st)
    cleaned_on = clean_data(train, cfg_on["data"]); cleaned_off = clean_data(train, cfg_off["data"])
    cols = sorted({r["column"] for r in cfg_on["data"]["derive_columns"]})
    touched = (cleaned_on[cols].fillna(-1e18) != cleaned_off[cols].fillna(-1e18)).any(axis=1)
    print(f"training rows with at least one recovered value: {int(touched.sum())} of {len(cleaned_on)} ({touched.mean():.1%}); values per column: {st['derived_values']}")


if __name__ == "__main__":
    direct_effect()
