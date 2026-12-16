# Historical: ran against commit 273fd83; the revenue-range simulation (src/revenue_range.py) was removed from the pipeline afterwards (tested, not adopted).
"""B2: conformal intervals for the spend (plain vs weighted) and the simulated revenue range, evaluated on the locked hold-out (reports/CONFORMAL.md).

    python reports/experiments/conformal_eval.py

Everything is estimated on out-of-fold predictions of the date-gap folds of the TRAINING part (returners only; the models of the current config, trained in temporary
folders by the review round: logistic regression with its tuned C, calibrated with isotonic regression on its out-of-fold probabilities; linear regression on log1p with
the regressor's own preprocessing). The half-life of the weighted version is chosen on the CV folds only. The hold-out is only used to report coverage, widths and
the revenue ranges: it is the FINAL CHECK of choices made on the CV folds (reports/experiments/cv_choices.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reports" / "experiments"))
import joblib
from src.calibration import ProbabilityCalibrator
from src.conformal import choose_half_life, conformal_interval, fit_conformal
from src.config import load_config
from src.data import load_training_data
from src.experiment import find_model, setup_classification, setup_regression
from src.metrics import build_scorers, cross_validate_pipeline
from src.model import build_pipeline
from src.revenue_range import error_weights_for, expected_total, level_groups, market_sigma, revenue_range, simulate_totals
from src.splits import date_gap_splits


def build():
    config = load_config("config.yaml")
    ctx = setup_classification(config)
    X, y, dates = ctx["X"], ctx["y"].to_numpy(), ctx["dates"]
    train, ho = ctx["train_idx"], ctx["holdout_idx"]
    data, _ = load_training_data(config)
    spend = data[config["regression"]["target"]].reindex(X.index).to_numpy(dtype=float)

    # classifier: out-of-fold probabilities -> isotonic calibrator -> calibrated hold-out probabilities
    clf = build_pipeline(ctx["prep"], find_model(config["models"], "logistic_regression"), config["feature_selection"], customer_column=ctx["weight_column"])
    clf.set_params(**joblib.load(ROOT / "reports/_work/final/classifier.joblib")["best_params"])
    _, oof_c = cross_validate_pipeline(clf, ctx["X_train"], ctx["y_train"], ctx["cv"], build_scorers(["roc_auc"]), "roc_auc")
    ok = ~np.isnan(oof_c)
    p_cal = ProbabilityCalibrator("isotonic").fit(oof_c[ok], ctx["y_train"].to_numpy()[ok]).predict(clf.fit(ctx["X_train"], ctx["y_train"]).predict_proba(ctx["X_holdout"])[:, 1])

    # regressor on the returners of the training part (linear regression, log1p), out-of-fold on date-gap folds of those rows
    reg_cfg = config["regression"]
    prep = setup_regression(config)["prep"]
    rows = train[(y[train] == 1) & ~np.isnan(spend[train])]
    X_r, y_r_log, d_r = X.iloc[rows], np.log1p(spend[rows]), dates.iloc[rows].reset_index(drop=True)
    cv_r = date_gap_splits(d_r, config["cv"]["n_splits"], config["cv"]["gap_days"])
    reg = build_pipeline(prep, find_model(reg_cfg["models"], "linear_regression"), reg_cfg.get("feature_selection", config["feature_selection"]), target_type="continuous")
    _, oof_r = cross_validate_pipeline(reg, X_r, y_r_log, cv_r, build_scorers(reg_cfg["metrics"], regression=True), reg_cfg["selection_metric"], regression=True)
    pred_hold = reg.fit(X_r, y_r_log).predict(ctx["X_holdout"])
    returned = y[ho] == 1
    known = ~(returned & np.isnan(spend[ho]))
    real = np.where(returned, np.nan_to_num(spend[ho]), 0.0)
    return {"ctx": ctx, "clf": clf, "oof_c": oof_c, "spend": spend, "rows": rows, "reg": reg, "X_r": X_r, "config": config, "oof_r": oof_r, "y_r_log": y_r_log, "d_r": d_r, "cv_r": cv_r, "spend_r": spend[rows], "p_cal": p_cal, "pred_hold": pred_hold,
            "real": real, "known": known, "returned": returned, "dates_ho": dates.iloc[ho].reset_index(drop=True)}


def quarter_labels(dates, n=4):
    order = dates.argsort(kind="stable").to_numpy()
    labels = np.empty(len(dates), dtype=int)
    labels[order] = np.arange(len(dates)) * n // len(dates)
    return labels


def main():
    d = build()
    config = d["config"]
    oof, y_log, dates, cv = d["oof_r"], d["y_r_log"], d["d_r"], d["cv_r"]
    print(f"calibration scores: {int((~np.isnan(oof)).sum())} out-of-fold errors of returners (training part, {dates[~np.isnan(oof)].min():%Y-%m-%d} to {dates[~np.isnan(oof)].max():%Y-%m-%d}); "
          f"median |error| {np.nanmedian(np.abs(y_log - oof)):.3f} on the log scale")
    best, table = choose_half_life(oof, y_log, dates, cv, 0.8)
    print("\n=== half-life chosen on the CV folds only (calibrate each fold with the earlier folds, look at its coverage; target 80%) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"chosen half-life: {best} days")

    bundle = {"log_target": True, "conformal": fit_conformal(oof, y_log, dates, half_life_days=best)}
    print("\nquantiles on the log scale:", {k: bundle["conformal"][k] for k in ("plain", "weighted")}, "| reference date", bundle["conformal"]["reference_date"])
    known_ret = d["known"] & d["returned"]
    pred, real = d["pred_hold"][known_ret], d["real"][known_ret]
    dates_ho = d["dates_ho"][known_ret].reset_index(drop=True)
    quarter = quarter_labels(dates_ho)
    top = real >= np.quantile(real, 0.9)
    print(f"\n=== hold-out returners with a known spend: {len(real)} (quarters by date, {len(real) // 4} each; top 10% = real spend >= {np.quantile(real, 0.9):,.0f} EUR) ===")
    rows = []
    for level in (0.8, 0.9):
        for version in ("plain", "weighted"):
            lo, hi = conformal_interval(bundle, pred, level=level, version=version)
            inside = (real >= lo) & (real <= hi)
            width = hi - lo
            rows.append({"level": level, "version": version, "coverage": inside.mean(), "mean width": width.mean(), "median width": np.median(width),
                         **{f"Q{q + 1}": inside[quarter == q].mean() for q in range(4)}, "top 10% spenders": inside[top].mean(),
                         "q (log)": bundle["conformal"][version][str(level)]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 5 else f"{v:,.0f}"))
    print("quarters:", [f"Q{q + 1} {dates_ho[quarter == q].min():%Y-%m-%d}..{dates_ho[quarter == q].max():%Y-%m-%d}" for q in range(4)])

    # ---------------- revenue simulation
    print("\n=== revenue range by simulation on the hold-out customers (known spend), 10,000 simulated 90-day periods ===")
    known = d["known"]
    p, pred_all, real_all, dates_all = d["p_cal"][known], d["pred_hold"][known], d["real"][known], d["dates_ho"][known].reset_index(drop=True)
    ok = ~np.isnan(oof)
    errors, e_dates, e_pred = (y_log - oof)[ok], dates[ok], oof[ok]
    weights = error_weights_for(e_dates, best)
    sigma_plain = market_sigma(d["d_r"], np.expm1(y_log))
    sigma_clean = market_sigma(d["d_r"], np.expm1(y_log), correct_noise=True)
    print(f"errors: {len(errors)} out-of-fold log errors, mean {errors.mean():+.3f}, sd {errors.std():.3f}; market spread of the log change of the 90-day average spend between blocks: "
          f"plain {sigma_plain:.3f}, sampling-noise corrected {sigma_clean:.3f}")
    e_group, c_group = level_groups(e_pred, e_pred), level_groups(e_pred, pred_all)
    print("mean error by quintile of the predicted spend (out-of-fold):", [round(float(errors[e_group == g].mean()), 2) for g in range(5)],
          "| sd:", [round(float(errors[e_group == g].std()), 2) for g in range(5)])
    n_sims = config.get("conformal", {}).get("simulations", 10000)
    quarters, calendar = quarter_labels(dates_all), np.asarray(pd.PeriodIndex(dates_all, freq="Q").astype(str))
    print(f"real total {real_all.sum():,.0f} EUR over {int(known.sum())} customers; expected return rate (calibrated) {p.mean():.3f} vs real {d['returned'][known].mean():.3f}\n")
    rows = []
    for draws in ("pooled", "matched"):
        kw = dict(error_groups=e_group, customer_groups=c_group) if draws == "matched" else {}
        expected = expected_total(p, pred_all, errors, weights, **kw)
        for label, sigma in (("none", 0.0), ("plain", sigma_plain), ("corrected", sigma_clean)):
            totals = simulate_totals(p, pred_all, errors, weights, sigma_market=sigma, n_sims=n_sims, **kw)
            r = revenue_range(totals, 0.8)
            row = {"error draws": draws, "market spread": f"{label} ({sigma:.2f})", "sum of expected": expected, "median": r["median"], "80% low": r["low"], "80% high": r["high"],
                   "width / median": (r["high"] - r["low"]) / r["median"], "real total inside": r["low"] <= real_all.sum() <= r["high"]}
            for name, labels in (("4 quarters", quarters), ("calendar quarters", calendar)):
                inside = []
                for g in sorted(set(labels)):
                    m = labels == g
                    if m.sum() < 30:
                        continue
                    t = simulate_totals(p[m], pred_all[m], errors, weights, sigma_market=sigma, n_sims=n_sims, seed=7,
                                        **(dict(error_groups=e_group, customer_groups=c_group[m]) if draws == "matched" else {}))
                    rr = revenue_range(t, 0.8)
                    inside.append(rr["low"] <= real_all[m].sum() <= rr["high"])
                row[f"coverage {name}"] = f"{sum(inside)}/{len(inside)}"
            rows.append(row)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}" if abs(v) < 20 else f"{v:,.0f}"))


if __name__ == "__main__":
    main()
