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
    spend_if_returning = np.clip(np.expm1(pred) if regressor["log_target"] else pred, 0, None)

    returned = y_hold.to_numpy() == 1
    known = ~(returned & spend_hold.isna().to_numpy())              # a returner whose spend is unknown cannot be scored
    real = np.where(returned, spend_hold.fillna(0).to_numpy(), 0.0)
    return {"X_hold": X_hold, "prob": prob, "decided": decided, "returned": returned, "known": known, "real": real,
            "spend_if_returning": spend_if_returning, "train_spend_all": float(np.where(y_train == 1, spend_train.fillna(0), 0.0)[(y_train == 0) | spend_train.notna()].mean()),
            "train_spend_returners": float(spend_train[fit_rows].mean()), "n_train_scored": int(((y_train == 0) | spend_train.notna()).sum()),
            "f1": float(f1_score(y_hold, decided.astype(int))), "calibrated": calibrated_probability(classifier, prob)}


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


def fmt(frame: pd.DataFrame, cols: dict, digits: int = 1) -> str:
    head = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols)
    rows = ["| " + " | ".join((f"{row[c]:,.{digits}f}" if isinstance(row[c], (float, np.floating)) else f"{row[c]:,}" if isinstance(row[c], (int, np.integer)) else str(row[c]))
                              for c in cols) + " |" for _, row in frame.iterrows()]
    return head + "\n" + "\n".join(rows)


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
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport written to {path}")
