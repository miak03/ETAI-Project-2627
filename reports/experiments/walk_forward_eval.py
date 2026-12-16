# Historical: ran against commit 273fd83; the walk-forward code (src/walk_forward.py) was removed from the pipeline afterwards (tested, not adopted).
"""Walk-forward evaluation on the hold-out (reports/WALK_FORWARD.md): train once vs every 3 months vs every month.

    python reports/experiments/walk_forward_eval.py          # about 10 minutes; caches in reports/_work/walk_forward_eval.pkl

Deployed settings from the saved bundles (classifier: tuned hyperparameters incl. the feature-selection vote; regressor: linear regression on
log1p), NO re-tuning. At each retrain date s the pipelines are refit on all rows dated before s - 98 days (real labels, all known by s) and predict
the hold-out rows in [s, next s). The feature selection inside the pipeline is refit too (a learned step, like the preprocessing).
Threshold: (fixed) the bundle's, or (re-estimated) the F1-optimal one of the out-of-fold probabilities of the rows available at s.
"""
import pickle
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.bias_correction import bundle_eur
from src.config import load_config
from src.data import classification_xy, load_training_data
from src.metrics import build_scorers, cross_validate_pipeline, customer_report, f1_threshold
from src.experiment import setup_classification
from src.splits import date_gap_splits
from src.walk_forward import training_mask, window_mask, windows

CACHE = ROOT / "reports" / "_work" / "walk_forward_eval.pkl"
SCHEDULES = {"once": None, "every 3 months": 3, "every month": 1}


def compute():
    config = load_config("config.yaml")
    gap = config["cv"]["gap_days"]
    clf, reg = joblib.load(ROOT / config["output"]["classifier_path"]), joblib.load(ROOT / config["output"]["regressor_path"])
    ctx = setup_classification(config)
    data, _ = load_training_data(config)
    X_all, y_all, _ = classification_xy(data, config)
    spend = data[config["regression"]["target"]].reindex(X_all.index).to_numpy(dtype=float)
    X, y = ctx["X"], ctx["y"].to_numpy()
    dates = ctx["dates"]                                     # aligned with X by position
    ho = ctx["holdout_idx"]
    first, end = dates.iloc[ho].min(), dates.iloc[ho].max() + pd.Timedelta(days=1)
    print(f"hold-out {first:%Y-%m-%d} to {end:%Y-%m-%d}: {len(ho)} rows", flush=True)
    scorers = build_scorers(["roc_auc"])
    out = {"config_gap": gap, "first": first, "end": end, "ho": ho, "y": y[ho], "dates": dates.iloc[ho].to_numpy(), "spend": spend[ho],
           "customers": X.iloc[ho][config["data"]["customer_column"]].to_numpy(), "runs": {}}
    cust_counts = ctx["counts"]
    out["counts"] = cust_counts
    for name, step in SCHEDULES.items():
        wins = windows(first, end, step) if step else [(first, end)]
        prob, thr_fixed, thr_re, reg_pred = (np.full(len(ho), np.nan) for _ in range(4))
        t_fit = t_thr = t_reg = 0.0
        rows_per_step = []
        for s, nxt in wins:
            tr = np.where(training_mask(dates, s, gap))[0]
            assert dates.iloc[tr].dt.normalize().max() <= s.normalize() - pd.Timedelta(days=gap)     # the gap rule
            pr_local = np.where(window_mask(dates.iloc[ho], s, nxt))[0]                   # positions inside the hold-out
            if not len(pr_local):
                continue
            Xtr, ytr = X.iloc[tr], y[tr]
            start = time.time()
            model = clone(clf["pipeline"]).fit(Xtr, ytr)
            t_fit += time.time() - start
            prob[pr_local] = model.predict_proba(X.iloc[ho[pr_local]])[:, 1]
            thr_fixed[pr_local] = clf["threshold"]
            start = time.time()                                                           # threshold re-estimated from out-of-fold probabilities
            cv = date_gap_splits(dates.iloc[tr].reset_index(drop=True), config["cv"]["n_splits"], gap)
            _, oof = cross_validate_pipeline(clone(clf["pipeline"]), Xtr, ytr, cv, scorers, "roc_auc")
            ok = ~np.isnan(oof)
            thr_re[pr_local] = f1_threshold(ytr[ok], oof[ok])
            t_thr += time.time() - start
            start = time.time()                                                           # regressor on the returners with a known spend
            rows = tr[(y[tr] == 1) & ~np.isnan(spend[tr])]
            rmodel = clone(reg["pipeline"]).fit(X.iloc[rows], np.log1p(spend[rows]))
            reg_pred[pr_local] = bundle_eur(reg, rmodel.predict(X.iloc[ho[pr_local]]))
            t_reg += time.time() - start
            rows_per_step.append((s, len(tr), len(pr_local)))
        out["runs"][name] = {"prob": prob, "thr_fixed": thr_fixed, "thr_re": thr_re, "reg_pred": reg_pred, "seconds_classifier": t_fit,
                             "seconds_threshold": t_thr, "seconds_regressor": t_reg, "steps": rows_per_step}
        print(f"{name}: {len(rows_per_step)} retrains, classifier fits {t_fit:.0f}s, threshold re-estimation {t_thr:.0f}s, regressor {t_reg:.0f}s", flush=True)
    return out


def main():
    data = pickle.load(open(CACHE, "rb")) if CACHE.exists() else None
    if data is None:
        data = compute()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(data, open(CACHE, "wb"))
    y, spend, dates = data["y"], data["spend"], pd.to_datetime(data["dates"])
    month = dates.to_period("M")
    returners = (y == 1) & ~np.isnan(spend)
    config = load_config("config.yaml")
    top_n = config.get("evaluation", {}).get("top_customers", 10)
    rows, month_scores = [], {}
    for name, r in data["runs"].items():
        prob = r["prob"]
        res = {"retraining": name, "steps": len(r["steps"])}
        for tag, thr in (("fixed threshold", r["thr_fixed"]), ("re-estimated threshold", r["thr_re"])):
            pred = (prob >= thr).astype(int)
            res[f"F1 ({tag})"] = f1_score(y, pred)
        res["ROC-AUC"] = roc_auc_score(y, prob)
        cr = customer_report(y, prob, r["thr_fixed"][0], data["customers"], data["counts"], top_n)
        res["weighted ROC-AUC"] = cr["roc_auc_weighted"]
        err = r["reg_pred"][returners] - spend[returners]
        res.update({"RMSE (returners)": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err))),
                    "mean predicted": float(r["reg_pred"][returners].mean()), "mean real": float(spend[returners].mean()),
                    "predicted / real": float(r["reg_pred"][returners].mean() / spend[returners].mean() * 100),
                    "classifier fit s": r["seconds_classifier"], "threshold re-est. s": r["seconds_threshold"], "regressor fit s": r["seconds_regressor"]})
        rows.append(res)
        # per month scores
        per = []
        for m in sorted(set(month)):
            sel = (month == m)
            if sel.sum() < 30 or len(set(y[sel])) < 2:
                continue
            per.append({"month": str(m), "n": int(sel.sum()), "auc": roc_auc_score(y[sel], prob[sel]),
                        "f1_fixed": f1_score(y[sel], (prob[sel] >= r["thr_fixed"][sel]).astype(int)), "f1_re": f1_score(y[sel], (prob[sel] >= r["thr_re"][sel]).astype(int)),
                        "pred_over_real": (r["reg_pred"][sel & returners].mean() / spend[sel & returners].mean() * 100) if (sel & returners).sum() > 5 else np.nan})
        month_scores[name] = pd.DataFrame(per).set_index("month")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"))
    print("\nthresholds: bundle", data["runs"]["once"]["thr_fixed"][0], "| re-estimated at each step:")
    for name, r in data["runs"].items():
        t = pd.Series(r["thr_re"]).dropna().unique()
        print(f"  {name}: {np.round(t, 3).tolist()}")
    print("\n=== paired comparison over the calendar months of the hold-out (monthly retraining (c) minus once (a)) ===")
    a, c = month_scores["once"], month_scores["every month"]
    common = a.index.intersection(c.index)
    for col, label in (("auc", "ROC-AUC"), ("f1_fixed", "F1, fixed threshold"), ("f1_re", "F1, re-estimated threshold")):
        d = (c.loc[common, col] - a.loc[common, col]).to_numpy()
        t = stats.ttest_rel(c.loc[common, col], a.loc[common, col])
        try:
            w = stats.wilcoxon(d).pvalue
        except ValueError:
            w = float("nan")
        print(f"{label:28s} months {len(common)}  mean diff {d.mean():+.4f}  sd {d.std(ddof=1):.4f}  monthly better in {(d > 0).sum()}/{len(d)}  paired t p {t.pvalue:.4f}  Wilcoxon p {w:.4f}")
    print("\nper-month ROC-AUC: once vs every 3 months vs every month")
    print(pd.DataFrame({"n": a.loc[common, "n"], "once": a.loc[common, "auc"], "3m": month_scores["every 3 months"].reindex(common)["auc"], "monthly": c.loc[common, "auc"]}).round(3).to_string())
    print("\nper-month mean predicted / real spend of returners (%): once vs every 3 months vs every month")
    print(pd.DataFrame({"once": a["pred_over_real"], "3m": month_scores["every 3 months"]["pred_over_real"], "monthly": c["pred_over_real"]}).round(0).to_string())
    d = (c["pred_over_real"] - a["pred_over_real"]).dropna()
    print(f"\npredicted/real spend of returners, monthly minus once: mean {d.mean():+.1f} points over {len(d)} months (paired t p {stats.ttest_rel(c.loc[d.index, 'pred_over_real'], a.loc[d.index, 'pred_over_real']).pvalue:.4f})")


if __name__ == "__main__":
    main()
