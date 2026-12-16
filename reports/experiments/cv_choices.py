# Historical: ran against commit 273fd83; the revenue-range simulation (src/revenue_range.py) was removed from the pipeline afterwards (tested, not adopted).
"""H3: check on the CV folds only (no hold-out) the two choices of the spend-uncertainty work that were first made after looking at the hold-out.

    python reports/experiments/cv_choices.py        (output: reports/experiments/cv_choices_output.txt)

A. Revenue simulation: pooled vs matched error draws. For each date-gap fold k >= 2 of the training part (fold 1 has no earlier folds to learn from):
   - the calibrator is fitted on the out-of-fold probabilities of the EARLIER folds only; the regressor is the one trained on the fold's training rows;
   - the errors drawn in the simulation and the market spread come only from data dated before the fold's start minus the 98-day gap (what was known then);
   - the whole validation period is simulated (10,000 periods) and compared with the fold's real total (non-returners = 0 EUR).
   Rule fixed before looking: the method with the smaller mean |bias| of the expected total over the folds; if within 2 points, the one whose 80% range
   contains the real total more often.
B. Conformal intervals: plain vs recency-weighted (half-life 120 days). For each fold k >= 2 of the returners' CV the scores of the EARLIER folds calibrate the
   interval that is checked on fold k (weights counted back from the start of fold k). Rule fixed before looking: the version with the smaller mean |coverage - level|
   over the folds; if within 0.01, the narrower one.
The hold-out is not used here (see conformal_eval.py for the final check).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "experiments"))
from conformal_eval import build
from src.calibration import ProbabilityCalibrator
from src.conformal import choose_half_life, conformal_quantile, decay_weights
from src.revenue_range import error_weights_for, expected_total, level_groups, market_sigma, revenue_range, simulate_totals

HALF_LIFE = 120.0


def revenue_folds(d, n_sims=10000):
    ctx, config = d["ctx"], d["config"]
    train, cv, gap = ctx["train_idx"], ctx["cv"], config["cv"]["gap_days"]
    X, dates, spend, y = ctx["X"], ctx["dates"], d["spend"], ctx["y"].to_numpy()
    oof_c, y_tr = d["oof_c"], ctx["y_train"].to_numpy()
    oof_r, y_log, d_r, spend_r = d["oof_r"], d["y_r_log"], d["d_r"], d["spend_r"]
    out, diag = [], []
    for k in range(1, len(cv)):
        tr_k, va_k = cv[k]
        va_abs, tr_abs = train[va_k], train[tr_k]
        prev = np.concatenate([cv[j][1] for j in range(k)])
        prev = prev[~np.isnan(oof_c[prev])]
        p = ProbabilityCalibrator("isotonic").fit(oof_c[prev], y_tr[prev]).predict(oof_c[va_k])
        fit_rows = tr_abs[(y[tr_abs] == 1) & ~np.isnan(spend[tr_abs])]
        reg = clone(d["reg"]).fit(X.iloc[fit_rows], np.log1p(spend[fit_rows]))
        known = ~((y[va_abs] == 1) & np.isnan(spend[va_abs]))
        pred = reg.predict(X.iloc[va_abs])
        real = np.where(y[va_abs] == 1, np.nan_to_num(spend[va_abs]), 0.0)
        p, pred, real = p[known], pred[known], real[known]
        start = dates.iloc[va_abs].min()
        known_before = (d_r < start - pd.Timedelta(days=gap)).to_numpy()
        ok = known_before & ~np.isnan(oof_r)
        errors, e_dates, e_pred = (y_log - oof_r)[ok], d_r[ok], oof_r[ok]
        w = error_weights_for(e_dates, HALF_LIFE)
        e_group, c_group = level_groups(e_pred, e_pred), level_groups(e_pred, pred)
        sigma = market_sigma(d_r[known_before], spend_r[known_before], correct_noise=True)
        ret = np.where(known, y[va_abs] == 1, False)[known]
        fold_err = np.log1p(real[ret]) - pred[ret]
        diag.append({"fold": k + 1, "predicted return rate": p.mean(), "real return rate": ret.mean(), "known errors n": len(errors), "known err mean": errors.mean(), "known err sd": errors.std(),
                     "fold err mean": fold_err.mean(), "fold err sd": fold_err.std(), "real mean spend (returners)": real[ret].mean(),
                     "mean spend, known errors, matched": expected_total(np.ones(ret.sum()), pred[ret], errors, w, error_groups=e_group, customer_groups=c_group[ret]) / ret.sum()})
        for draws in ("pooled", "matched"):
            kw = dict(error_groups=e_group, customer_groups=c_group) if draws == "matched" else {}
            exp = expected_total(p, pred, errors, w, **kw)
            for market, s in (("with market factor", sigma), ("without", 0.0)):
                r = revenue_range(simulate_totals(p, pred, errors, w, sigma_market=s, n_sims=n_sims, **kw), 0.8)
                out.append({"fold": k + 1, "validation from": f"{start:%Y-%m}", "customers": len(real), "errors known": int(ok.sum()), "sigma market": round(sigma, 3),
                            "draws": draws, "market": market, "real total": real.sum(), "expected total": exp, "bias %": (exp / real.sum() - 1) * 100,
                            "median": r["median"], "low": r["low"], "high": r["high"], "width/median %": (r["high"] - r["low"]) / r["median"] * 100,
                            "inside": r["low"] <= real.sum() <= r["high"]})
    return pd.DataFrame(out), pd.DataFrame(diag)


def conformal_folds(d):
    oof, y_log, dates, cv = d["oof_r"], d["y_r_log"], d["d_r"], d["cv_r"]
    scores = np.abs(y_log - oof)
    out = []
    for level in (0.8, 0.9):
        for k in range(1, len(cv)):
            earlier = np.concatenate([va for _, va in cv[:k]])
            earlier = earlier[~np.isnan(scores[earlier])]
            here = cv[k][1][~np.isnan(scores[cv[k][1]])]
            reference = dates.iloc[here].min()
            pred = oof[here]
            for version, half_life in (("plain", None), ("weighted", HALF_LIFE)):
                q = conformal_quantile(scores[earlier], level, decay_weights(dates.iloc[earlier], reference, half_life))
                width = np.expm1(pred + q) - np.expm1(pred - q)
                out.append({"level": level, "fold": k + 1, "validation from": f"{reference:%Y-%m}", "version": version, "n": len(here), "q (log)": q,
                            "coverage": float(np.mean(scores[here] <= q)), "median width": float(np.median(width)), "mean width": float(np.mean(width))})
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    d = build()
    fmt = lambda v: f"{v:,.3f}" if abs(v) < 5 else f"{v:,.0f}"
    print("=== B. Conformal intervals on the CV folds (returners; earlier folds calibrate, the fold is checked) ===")
    c = conformal_folds(d)
    print(c.to_string(index=False, float_format=fmt))
    summary = []
    for (level, version), g in c.groupby(["level", "version"]):
        summary.append({"level": level, "version": version, "mean coverage": g.coverage.mean(), "mean |cov - level|": (g.coverage - level).abs().mean(),
                        "min coverage": g.coverage.min(), "folds below level": int((g.coverage < level).sum()), "mean median-width EUR": g["median width"].mean()})
    summary = pd.DataFrame(summary)
    print("\nsummary over the folds:")
    print(summary.to_string(index=False, float_format=fmt))
    for level in (0.8, 0.9):
        s = summary[summary.level == level].set_index("version")
        gap = s["mean |cov - level|"]
        pick = "weighted" if gap["weighted"] < gap["plain"] - 0.01 else "plain" if gap["plain"] < gap["weighted"] - 0.01 else min(("plain", "weighted"), key=lambda v: s.loc[v, "mean median-width EUR"])
        print(f"level {level}: rule picks {pick}")
    best, table = choose_half_life(d["oof_r"], d["y_r_log"], d["d_r"], d["cv_r"], 0.8)
    print("\nhalf-life table (same folds, level 0.8; inf = plain):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== A. Revenue simulation on the CV folds (known-at-the-time errors and market spread, calibrator from earlier folds) ===")
    r, diag = revenue_folds(d)
    print(r.to_string(index=False, float_format=fmt))
    summ = r.groupby(["draws", "market"]).agg(mean_abs_bias=("bias %", lambda v: v.abs().mean()), mean_bias=("bias %", "mean"), inside=("inside", "sum"), folds=("inside", "size"),
                                              width=("width/median %", "mean"))
    print("\nsummary over the folds:")
    print(summ.to_string(float_format=lambda v: f"{v:.1f}"))
    s = summ.xs("with market factor", level="market")
    a = s["mean_abs_bias"]
    pick = "matched" if a["matched"] < a["pooled"] - 2 else "pooled" if a["pooled"] < a["matched"] - 2 else max(("pooled", "matched"), key=lambda m: s.loc[m, "inside"])
    print(f"rule picks: {pick} draws")
    print("\nwhy both overstate on the early folds (what the simulation knew vs what happened in the fold):")
    print(diag.to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
