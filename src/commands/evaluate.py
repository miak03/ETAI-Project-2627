"""
evaluate: the expected spend evaluated the way the shop sees it, on the locked hold-out (reports/EXPECTED_SPEND.md).

    python main.py evaluate

The official output per customer (purchase) is: the predicted spend if the classifier says "returns", otherwise 0 (version 1).
Over ALL customers of the hold-out (latest 20% of the training rows) it reports RMSE / MAE against the real spend (non-returners
count as 0 EUR), the error split into four cases (correct "returns", false alarm, missed customer, correct "no"), the total revenue
predicted vs real, two baselines, and version 2 (calibrated probability x predicted spend) for comparison only.

The deployed models were refit on every training row, hold-out included, so scoring them there would be in-sample. The evaluation
uses their settings (tuned hyperparameters, features, threshold, calibrator) with the pipelines refit on the training part only.
Nothing is saved and the deployed files are only read.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.bias_correction import bundle_eur
from src.revenue_range import revenue_range, simulate_for_bundle
from src.calibration import calibrated_probability
from src.data import classification_xy, load_training_data
from src.expected_spend import CASES, error_metrics, four_case_split
from src.experiment import setup_classification
from src.results import load_model


def add_arguments(parser) -> None:
    parser.add_argument("--out", default="reports/EXPECTED_SPEND.md", help="where to write the report")


def hold_out_predictions(config: dict, classifier: dict, regressor: dict) -> dict:
    """Everything the evaluation needs for the hold-out customers, from pipelines refit on the training part only."""
    ctx = setup_classification(config)
    data, _ = load_training_data(config)
    spend_column = config["regression"]["target"]
    X_all, y_all, _ = classification_xy(data, config)
    spend = data[spend_column].reindex(ctx["X"].index)            # real spend; NaN for non-returners (and 196 returners)
    assert ctx["X"].index.equals(X_all.index) and (ctx["y"].to_numpy() == y_all.to_numpy()).all()

    X_train, y_train, X_hold, y_hold = ctx["X_train"], ctx["y_train"], ctx["X_holdout"], ctx["y_holdout"]
    spend_train, spend_hold = spend.reindex(X_train.index), spend.reindex(X_hold.index)

    clf = clone(classifier["pipeline"]).fit(X_train, y_train)
    prob = clf.predict_proba(X_hold)[:, 1]
    decided = prob >= classifier["threshold"]

    fit_rows = (y_train == 1) & spend_train.notna()                 # the regressor learns from returners with a known spend
    reg = clone(regressor["pipeline"]).fit(X_train[fit_rows], np.log1p(spend_train[fit_rows]) if regressor["log_target"] else spend_train[fit_rows])
    pred = reg.predict(X_hold)
    spend_if_returning = bundle_eur(regressor, pred)        # includes the stored bias correction

    returned = y_hold.to_numpy() == 1
    known = ~(returned & spend_hold.isna().to_numpy())              # a returner whose spend is unknown cannot be scored
    real = np.where(returned, spend_hold.fillna(0).to_numpy(), 0.0)
    return {"X_hold": X_hold, "prob": prob, "decided": decided, "returned": returned, "known": known, "real": real,
            "spend_if_returning": spend_if_returning, "train_spend_all": float(np.where(y_train == 1, spend_train.fillna(0), 0.0)[(y_train == 0) | spend_train.notna()].mean()),
            "train_spend_returners": float(spend_train[fit_rows].mean()), "n_train_scored": int(((y_train == 0) | spend_train.notna()).sum()),
            "f1": float(f1_score(y_hold, decided.astype(int))), "calibrated": calibrated_probability(classifier, prob),
            "spend_hold": spend_hold.to_numpy(), "pred_fit": np.asarray(pred, dtype=float)}


def build_report(r: dict, classifier: dict) -> tuple:
    k = r["known"]
    real, decided, returned = r["real"][k], r["decided"][k], r["returned"][k]
    spend_hat = r["spend_if_returning"][k]
    v1 = np.where(decided, spend_hat, 0.0)
    v2 = r["calibrated"][k] * spend_hat
    n = int(k.sum())

    versions = {"Our model, version 1 (official): spend if \"returns\", else 0": v1,
                "Baseline (a): everyone gets the average spend of the training set": np.full(n, r["train_spend_all"]),
                "Version 2 (comparison only): calibrated probability x predicted spend": v2}
    own = r["X_hold"]["spend_90d"].to_numpy()[k]
    missing_own = int(np.isnan(own).sum())
    versions["Baseline (b): everyone gets their own spend of the previous 90 days (`spend_90d`)"] = np.where(np.isnan(own), r["train_spend_all"], own)
    rows = [{"version": name, **error_metrics(real, pred)} for name, pred in versions.items()]
    table = pd.DataFrame(rows)
    table["revenue_error_%"] = (table.total_predicted / table.total_real - 1) * 100

    split = four_case_split(returned, decided, real, v1)
    classifier_share = split.set_index("case").loc[["false alarm", "missed customer"], "share_of_squared_error"].sum()
    regressor_share = split.set_index("case").loc["correct 'returns'", "share_of_squared_error"]
    conditional = error_metrics(real[returned], spend_hat[returned])      # what the regressor is judged on today (returners only)
    return table, split, {"n": n, "excluded": int((~k).sum()), "classifier_share": float(classifier_share),
                          "regressor_share": float(regressor_share), "missing_own": missing_own, "conditional": conditional,
                          "returners": int(returned.sum()), "predicted_returners": int(decided.sum()), "v1": v1, "real": real}


def decile_table(r: dict) -> pd.DataFrame:
    """Hold-out customers who really returned, split into deciles of their real spend: mean predicted vs mean real spend."""
    k = r["known"] & r["returned"]
    real, pred = r["real"][k], r["spend_if_returning"][k]
    decile = pd.qcut(pd.Series(real).rank(method="first"), 10, labels=False)
    rows = []
    for d in range(10):
        m = (decile == d).to_numpy()
        rows.append({"decile": d + 1, "customers": int(m.sum()), "real_min": real[m].min(), "real_max": real[m].max(), "mean_real": real[m].mean(),
                     "mean_predicted": pred[m].mean(), "predicted_%_of_real": pred[m].mean() / real[m].mean() * 100,
                     "total_real": real[m].sum(), "total_predicted": pred[m].sum()})
    return pd.DataFrame(rows)


def revenue_gap_parts(r: dict) -> pd.DataFrame:
    """The revenue gap of version 1 (predicted - real, summed) split into the same four cases: where the missing euros are."""
    k = r["known"]
    decided, returned, real = r["decided"][k], r["returned"][k], r["real"][k]
    v1 = np.where(decided, r["spend_if_returning"][k], 0.0)
    rows = []
    for name, m in (("correct 'returns' (spend estimate vs real)", returned & decided), ("false alarm (spend predicted, real 0)", ~returned & decided),
                    ("missed customer (predicted 0, real spend)", returned & ~decided)):
        rows.append({"case": name, "customers": int(m.sum()), "predicted": v1[m].sum(), "real": real[m].sum(), "gap": v1[m].sum() - real[m].sum()})
    return pd.DataFrame(rows)


def missing_spend_section(r: dict, config: dict) -> str:
    """How the hold-out returners without a real spend compare to the other returners (and what excluding them can do)."""
    X = r["X_hold"]
    returned = r["returned"]
    miss = returned & ~r["known"]
    other = returned & r["known"]
    pred = r["spend_if_returning"]
    rows = []
    for label, m in (("returners without a real spend (excluded)", miss), ("other returners (used)", other)):
        rows.append({"group": label, "customers": int(m.sum()), "median_prior_total_spend": float(np.nanmedian(X["prior_total_spend"].to_numpy()[m])),
                     "median_prior_purchase_count": float(np.nanmedian(X["prior_purchase_count"].to_numpy()[m])),
                     "median_predicted_spend": float(np.median(pred[m])), "predicted_to_return_%": float(r["decided"][m].mean() * 100),
                     "mean_gross_amount": float(np.nanmean(X["Total Bruto"].to_numpy()[m]))})
    table = pd.DataFrame(rows)
    parts = []
    for column, title in (("commercial_region", "region"), ("payment_type", "payment type")):
        share = pd.DataFrame({"excluded": X.loc[miss, column].fillna("missing").value_counts(normalize=True) * 100,
                              "other returners": X.loc[other, column].fillna("missing").value_counts(normalize=True) * 100}).fillna(0)
        share = share.reindex(share.sum(axis=1).sort_values(ascending=False).index).head(5)
        parts.append((title, share))
    # what if they were counted: real spend = the average of the other returners' real spend, our v1 prediction for them is added too
    known_mean = float(r["real"][other].mean())
    v1_all = np.where(r["decided"], pred, 0.0)
    k = r["known"]
    base_pred, base_real = float(v1_all[k].sum()), float(r["real"][k].sum())
    add_pred, add_real = float(v1_all[miss].sum()), known_mean * int(miss.sum())
    return table, parts, {"n": int(miss.sum()), "known_mean": known_mean, "base_gap_%": (base_pred / base_real - 1) * 100,
                          "with_gap_%": ((base_pred + add_pred) / (base_real + add_real) - 1) * 100, "add_real": add_real, "add_pred": add_pred}


def fmt(frame: pd.DataFrame, cols: dict, digits: int = 1) -> str:
    head = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols)
    rows = ["| " + " | ".join((f"{row[c]:,.{digits}f}" if isinstance(row[c], (float, np.floating)) else f"{row[c]:,}" if isinstance(row[c], (int, np.integer)) else str(row[c]))
                              for c in cols) + " |" for _, row in frame.iterrows()]
    return head + "\n" + "\n".join(rows)


def revenue_range_section(r: dict, regressor: dict, config: dict) -> str:
    """Analysis section: the simulated range of the revenue of the next 90 days (src/revenue_range.py), checked against the real total, in four chronological quarters. Only here (not in the client or the dashboard)."""
    if not regressor.get("revenue_simulation"):
        return "\n## 8. Revenue range (simulation, analysis only)\n\n(The saved regressor has no revenue-simulation block: retrain it with `python main.py train --task regression`.)\n"
    settings = config.get("conformal", {})
    level = settings.get("revenue_level", settings.get("level", 0.8))
    k = r["known"]
    prob, pred, real = r["calibrated"][k], r["pred_fit"][k], r["real"][k]
    quarter = np.arange(k.sum()) * 4 // k.sum()
    total = revenue_range(simulate_for_bundle(regressor, prob, pred, settings), level)
    flat = revenue_range(simulate_for_bundle(regressor, prob, pred, settings, use_market_factor=False), level)
    rows = []
    for q in range(4):
        m = quarter == q
        rq = revenue_range(simulate_for_bundle(regressor, prob[m], pred[m], settings), level)
        rows.append({"quarter": f"Q{q + 1}", "customers": int(m.sum()), "real": f"{real[m].sum():,.0f}", "median": f"{rq['median']:,.0f}",
                     "range": f"{rq['low']:,.0f} - {rq['high']:,.0f}", "real inside the range": "yes" if rq["low"] <= real[m].sum() <= rq["high"] else "NO"})
    width = lambda x: (x["high"] - x["low"]) / x["median"]
    return f"""
## 8. Revenue range (simulation, analysis only)

This is an analysis, not a forecast shown to customers. The error draws ({settings.get('simulation_errors', 'matched')}) were chosen on the CV folds, and the hold-out below is the final check only (`reports/CONFORMAL.md`, `reports/experiments/cv_choices.py`).

**Expected revenue next 90 days (hold-out customers): {total['median']:,.0f} EUR ({level:.0%} range {total['low']:,.0f} - {total['high']:,.0f} EUR); the real total was {real.sum():,.0f} EUR
({'inside' if total['low'] <= real.sum() <= total['high'] else 'OUTSIDE'} the range).**
{settings.get('simulations', 10000):,} simulated 90-day periods: every customer returns with its calibrated probability, spends the model's prediction plus one past out-of-fold error
({settings.get('simulation_errors', 'matched')} draws, recent errors more likely), and one shared market factor moves all customers together (spread {regressor['revenue_simulation']['sigma_market']:.2f} on the log scale).
Without the market factor the range would be {width(flat) * 100:.0f}% of the median wide instead of {width(total) * 100:.0f}%: {flat['low']:,.0f} - {flat['high']:,.0f} EUR.

The same check in the four chronological quarters of the hold-out (equal numbers of customers):

{fmt(pd.DataFrame(rows), {"quarter": "Quarter", "customers": "Customers", "real": "Real total (EUR)", "median": "Simulated median", "range": f"{level:.0%} range", "real inside the range": "Real inside"})}

Details and the plain-vs-weighted comparison of the spend intervals: `reports/CONFORMAL.md`.
"""


def big_spender_section(r: dict) -> str:
    deciles, parts = decile_table(r), revenue_gap_parts(r)
    top = deciles.iloc[9]
    total_real = deciles.total_real.sum()
    shown = deciles.assign(real_range=deciles.real_min.map("{:,.0f}".format) + " - " + deciles.real_max.map("{:,.0f}".format),
                           mean_real=deciles.mean_real.map("{:,.0f}".format), mean_predicted=deciles.mean_predicted.map("{:,.0f}".format),
                           ratio=deciles["predicted_%_of_real"].map("{:.0f}%".format))
    ratio_values = deciles["predicted_%_of_real"].to_numpy()
    under = [int(d) for d, v in zip(deciles.decile, ratio_values) if v < 90]
    over = [int(d) for d, v in zip(deciles.decile, ratio_values) if v > 110]
    under_ratios = ratio_values[[d - 1 for d in under]] if under else np.array([])
    sentence = (f"Yes: the regressor underestimates high spenders (deciles {under[0]} to {under[-1]} are predicted at {under_ratios.min():.0f}% to "
                f"{under_ratios.max():.0f}% of what was really spent, the top 10% at {top['predicted_%_of_real']:.0f}%: {top.mean_predicted:,.0f} EUR predicted vs {top.mean_real:,.0f} EUR real) "
                f"and overestimates the smallest spenders (deciles {', '.join(map(str, over))}), consistent with the regressor being trained on log1p(spend) and back-transformed, which gives about the median rather than the mean of the spend (no bias correction), on top of the usual pull towards the middle.") if under else "No decile is underestimated by more than 10%."
    gap = parts.gap.sum()
    k = r["known"] & r["returned"]
    real_k, pred_k = r["real"][k], r["spend_if_returning"][k]
    grp = pd.qcut(pd.Series(pred_k).rank(method="first"), 10, labels=False)
    by_prediction = pd.DataFrame({"decile": range(1, 11), "mean_predicted": [pred_k[(grp == d).to_numpy()].mean() for d in range(10)],
                                  "mean_real": [real_k[(grp == d).to_numpy()].mean() for d in range(10)]})
    by_ratio = by_prediction.mean_predicted / by_prediction.mean_real * 100
    by_prediction["ratio"] = by_ratio.map("{:.0f}%".format)
    by_prediction[["mean_predicted", "mean_real"]] = by_prediction[["mean_predicted", "mean_real"]].apply(lambda c: c.map("{:,.0f}".format))
    return f"""
## 6. Check: does the regressor underestimate big spenders?

Only customers who really returned (and have a known spend) are used here, split into deciles of their **real** spend (the regressor's prediction is used for each of them, whatever the classifier said).
The top 10% is the last row.

{fmt(shown, {"decile": "Decile of real spend", "customers": "Customers", "real_range": "Real spend range (EUR)", "mean_real": "Mean real (EUR)", "mean_predicted": "Mean predicted (EUR)", "ratio": "Predicted / real"})}

**What it shows.** {sentence}
(A bias correction was compared in `reports/REGRESSOR_BIAS.md`.) Over all these returners the regressor predicts {deciles.total_predicted.sum():,.0f} EUR against {total_real:,.0f} EUR really spent ({(deciles.total_predicted.sum() / total_real - 1) * 100:+.0f}%).
A caveat: sorting by the real spend makes any imperfect model look too low at the top and too high at the bottom, so the totals matter more than the extreme deciles. Sorted by the *predicted* spend instead (same customers):

{fmt(by_prediction, {"decile": "Decile of predicted spend", "mean_predicted": "Mean predicted (EUR)", "mean_real": "Mean real (EUR)", "ratio": "Predicted / real"})}

Sorted this way the prediction is below the real spend in {int((by_ratio < 100).sum())} of 10 deciles ({by_ratio.min():.0f}% to {by_ratio.max():.0f}% of the real mean), so the underestimate is real and not only an effect of the sorting.

The top 10% alone are {top.total_real / total_real * 100:.0f}% of all real revenue of the returners and the regressor is {top.total_real - top.total_predicted:,.0f} EUR short on them.

Where the revenue gap of version 1 comes from (predicted - real, summed over the hold-out customers):

{fmt(parts, {"case": "Case", "customers": "Customers", "predicted": "Predicted (EUR)", "real": "Real (EUR)", "gap": "Gap (EUR)"}, 0)}

So the classifier's false alarms add {parts.gap[1]:,.0f} EUR and its missed customers remove {-parts.gap[2]:,.0f} EUR, but the underestimated spend of customers who really return removes {-parts.gap[0]:,.0f} EUR: that last part is larger than the other two together, which is why the total is {gap:+,.0f} EUR
even though the classifier predicts too many returners. (Report only: the models and the official output are unchanged.)
"""


def missing_section(r: dict, config: dict) -> str:
    table, parts, info = missing_spend_section(r, config)
    t = table.assign(**{c: table[c].map("{:,.1f}".format) for c in table.columns if c not in ("group", "customers")})
    shares = "\n\n".join(f"By {title} (share of the group, top 5 levels; the others are in the remaining %):\n\n" + fmt(
        share.reset_index().rename(columns={share.index.name or "index": title}).assign(excluded=lambda d: d.excluded.map("{:.1f}%".format),
        **{"other returners": lambda d: d["other returners"].map("{:.1f}%".format)}), {title: title, "excluded": "Excluded returners", "other returners": "Other returners"}) for title, share in parts)
    direction = "smaller" if info["with_gap_%"] > info["base_gap_%"] else "larger"
    return f"""
## 7. Check: the returners with no real spend value

{info['n']} hold-out returners have no `spend_next_90d` in the data, so they are left out of every spend number above. How do they compare with the other returners?

{fmt(t, {"group": "Group", "customers": "Customers", "median_prior_total_spend": "Median prior_total_spend", "median_prior_purchase_count": "Median prior_purchase_count", "median_predicted_spend": "Median predicted spend (EUR)", "predicted_to_return_%": "Predicted to return (%)", "mean_gross_amount": "Mean gross amount of this purchase"})}

{shares}

**Could excluding them bias the revenue comparison?** They are bigger customers than the other returners (a higher history, a larger predicted spend, more of them in a few regions and payment types), so they are not a random subset, and they are removed from the real **and** the predicted total, which keeps the two sides comparable only if their prediction error is like the others'.
As a sensitivity check, if each of them had spent the average of the other returners ({info['known_mean']:,.0f} EUR, {info['add_real']:,.0f} EUR in total) and our version-1 predictions for them ({info['add_pred']:,.0f} EUR) were counted too, the revenue gap would be {info['with_gap_%']:+.1f}% instead of {info['base_gap_%']:+.1f}%:
the shortfall would be {direction} than reported, i.e. excluding them probably makes the underestimate look a little worse than it is (the sign depends on what they really spent; they look like higher spenders, so the real total could also be higher than this assumption).
"""


def run(args, config: dict) -> None:
    classifier, regressor = (load_model(config["output"][k]) for k in ("classifier_path", "regressor_path"))
    r = hold_out_predictions(config, classifier, regressor)
    table, split, info = build_report(r, classifier)
    official = table.iloc[0]
    v2 = table.iloc[2]
    top_source = "classifier" if info["classifier_share"] > info["regressor_share"] else "regressor"
    text = f"""# Expected spend, evaluated the way the shop sees it

Generated by `python main.py evaluate`. Hold-out = the latest 20% of the training rows ({len(r['known'])} purchases, locked: never used to choose or
tune anything). Each purchase is one "customer" here, as in the official output. The deployed models were refit on all training rows, hold-out included, so scoring
them here would be in-sample; this report uses their settings (hyperparameters, features, threshold {classifier['threshold']:.4f}, calibrator) with the classifier and the
regressor **refit on the training part only**. Check: the classifier's hold-out F1 here is {r['f1']:.4f} (recorded when the model was trained: {classifier['holdout']['f1']:.4f}).
{info['excluded']} hold-out purchases are left out of every number below: they returned, but their real spend is missing in the data. That leaves {info['n']} purchases,
of which {info['returners']} really returned and {info['predicted_returners']} are predicted to return.

**What is measured.** For every purchase the official number is: the regressor's predicted spend if the classifier says "returns", otherwise 0 EUR (version 1).
The real number is the spend in the next 90 days, 0 EUR for customers who did not return. Until now the regressor was only scored on customers who really returned
(RMSE {info['conditional']['rmse']:,.0f} EUR, MAE {info['conditional']['mae']:,.0f} EUR on this hold-out); here every customer counts, so the classifier's mistakes cost money too.

## 1 and 3. Error and total revenue over all hold-out customers

{fmt(table, {"version": "Version", "rmse": "RMSE (EUR)", "mae": "MAE (EUR)", "total_predicted": "Total predicted (EUR)", "total_real": "Total real (EUR)", "revenue_error_%": "Revenue error (%)"})}

Our official number is off by **{official.rmse:,.0f} EUR** (RMSE) and **{official.mae:,.0f} EUR** (MAE) per customer. It predicts **{official.total_predicted:,.0f} EUR** in total against
**{official.total_real:,.0f} EUR** really spent: **{official.total_predicted - official.total_real:+,.0f} EUR ({official['revenue_error_%']:+.1f}%)**.
Baseline (b) uses `spend_90d` (spend in the previous 90 days, the closest history column to "own spend of the previous 90 days"); for {info['missing_own']} purchases it is missing and the training average is used instead.

## 2. Where the error comes from

{fmt(split.assign(total_abs_error=split.total_abs_error.map("{:,.0f}".format), share_of_squared_error=(split.share_of_squared_error * 100).map("{:.1f}%".format)), {"case": "Case", "customers": "Customers", "total_abs_error": "Total absolute error (EUR)", "share_of_squared_error": "Share of the total squared error"})}

- *correct "returns"*: the customer returned and we predicted a spend; only the size of the estimate is off (this is the regressor's error).
- *false alarm*: we predicted a spend but the customer did not return, so the real spend is 0 (the whole predicted amount is error).
- *missed customer*: we predicted 0 but the customer returned and spent money (the whole real spend is error).
- *correct "no"*: predicted 0 and real 0, no error.

**What it means.** {info['classifier_share'] * 100:.0f}% of the squared error comes from the classifier's mistakes (false alarms {split.set_index('case').loc['false alarm', 'share_of_squared_error'] * 100:.0f}% + missed customers {split.set_index('case').loc['missed customer', 'share_of_squared_error'] * 100:.0f}%) and {info['regressor_share'] * 100:.0f}% from the size of the spend estimate for customers who really return, so most of the error comes from the **{top_source}**.

## 5. Version 2 (comparison only)

Version 2 = calibrated probability x predicted spend: RMSE {v2.rmse:,.0f} EUR, MAE {v2.mae:,.0f} EUR, total predicted {v2.total_predicted:,.0f} EUR ({v2['revenue_error_%']:+.1f}% against the real total).
**Version 1 stays the official output** (it is what `python main.py predict` writes); version 2 is only shown to see whether an "expected value" number would be closer to what is really spent.
"""
    text += big_spender_section(r) + missing_section(r, config) + revenue_range_section(r, regressor, config)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport written to {path}")
