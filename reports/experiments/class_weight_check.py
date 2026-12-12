"""A3: class weighting across the classification candidates. Full auto selection (all candidates tuned, one_se on F1) with
   mixed (the config as it is: balanced for logistic regression, random forest, LightGBM; none for HGB and XGBoost), none for all, balanced for all.

    python reports/experiments/class_weight_check.py run mixed|none|balanced      # each about 6 minutes, via the real `train`
    python reports/experiments/class_weight_check.py analyse
"""
import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "experiments"))
from make_config import make

WORK = ROOT / "reports" / "_work"


def prepare(variant: str) -> Path:
    path = make(f"classweight_{variant}", [])
    config = yaml.safe_load(path.read_text())
    if variant != "mixed":
        from src.config import load_config
        from src.data import classification_xy, load_training_data
        base = load_config(str(ROOT / "config.yaml"))
        data, _ = load_training_data(base)
        y = classification_xy(data, base)[1]
        ratio = float((y == 0).sum() / (y == 1).sum())              # XGBoost has no class_weight: balanced = scale_pos_weight n_neg / n_pos
        for m in config["models"]:
            params = m.setdefault("params", {})
            params.pop("class_weight", None)
            params.pop("scale_pos_weight", None)
            if variant == "balanced":
                if m["class"] == "XGBClassifier":
                    params["scale_pos_weight"] = round(ratio, 4)
                else:
                    params["class_weight"] = "balanced"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return path


def analyse():
    from src.metrics import corrected_paired_test, validation_train_ratio
    ms = lambda a: f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"
    runs = {v: pickle.load(open(WORK / f"ensemble_check_classweight_{v}.pkl", "rb")) for v in ("mixed", "none", "balanced")}
    for v, r in runs.items():
        print(f"\n=== class weights: {v} -> auto chooses {r['chosen']} ===")
        print(r["selection_table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        for name, rec in r["records"].items():
            print(f"  {name:24s} CV F1 {ms(rec['fold_f1'])}  CV ROC-AUC {ms(rec['fold_scores']['validation'])}  thr {rec['threshold']:.4f}  hold-out F1 {rec['holdout']['f1']:.4f} AUC {rec['holdout']['roc_auc']:.4f}")
    ratio = 0.5
    print("\n=== paired per-fold F1 of each variant's CHOSEN model vs 'none' ===")
    base = runs["none"]["records"][runs["none"]["chosen"]]["fold_f1"]
    for v in ("mixed", "balanced"):
        other = runs[v]["records"][runs[v]["chosen"]]["fold_f1"]
        d = np.asarray(other) - np.asarray(base)
        print(f"{v} ({runs[v]['chosen']}) - none ({runs['none']['chosen']}): per fold {np.round(d, 4).tolist()} mean {d.mean():+.4f} paired t p {stats.ttest_rel(other, base).pvalue:.3f}")
    print("\n=== same model (random forest) under each weighting: CV F1 per fold ===")
    for v, r in runs.items():
        print(f"  {v:9s} random_forest {np.round(r['records']['random_forest']['fold_f1'], 4).tolist()} mean {np.mean(r['records']['random_forest']['fold_f1']):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        import ensemble_check
        ensemble_check.run(f"classweight_{sys.argv[2]}", prepare(sys.argv[2]))
    else:
        analyse()
