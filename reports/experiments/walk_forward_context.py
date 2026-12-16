# Historical: ran against commit 273fd83; the walk-forward code (src/walk_forward.py) was removed from the pipeline afterwards (tested, not adopted).
"""Context for reports/WALK_FORWARD.md: the same walk-forward on the hold-out, but with UNTUNED models (the config's default parameters).

    python reports/experiments/walk_forward_context.py

An outside check with simplified models found large gains from monthly retraining; this shows what the same schedule does for the config's
default gradient boosting / logistic regression / random forest inside our pipeline (same features, selection, weighting, gap rule), to compare with
the deployed tuned random forest. ROC-AUC only (no threshold), all rows retrained each month on rows dated >= 98 days before the month start.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.metrics import customer_report
from src.experiment import find_model, setup_classification
from src.model import build_pipeline
from src.walk_forward import training_mask, window_mask, windows


def main():
    config = load_config("config.yaml")
    gap = config["cv"]["gap_days"]
    ctx = setup_classification(config)
    X, y, dates, ho = ctx["X"], ctx["y"].to_numpy(), ctx["dates"], ctx["holdout_idx"]
    first, end = dates.iloc[ho].min(), dates.iloc[ho].max() + pd.Timedelta(days=1)
    month = dates.iloc[ho].dt.to_period("M").to_numpy()
    rows = []
    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost"):
        model_cfg = find_model(config["models"], name)
        results = {}
        for label, step in (("once", None), ("every 3 months", 3), ("every month", 1)):
            prob = np.full(len(ho), np.nan)
            for s, nxt in (windows(first, end, step) if step else [(first, end)]):
                tr = np.where(training_mask(dates, s, gap))[0]
                pr = np.where(window_mask(dates.iloc[ho], s, nxt))[0]
                if not len(pr):
                    continue
                pipe = build_pipeline(ctx["prep"], model_cfg, config.get("feature_selection"), customer_column=ctx["weight_column"])
                prob[pr] = pipe.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[ho[pr]])[:, 1]
            results[label] = prob
        yh = y[ho]
        per = {k: pd.Series({m: roc_auc_score(yh[month == m], p[month == m]) for m in sorted(set(month)) if (month == m).sum() >= 30 and len(set(yh[month == m])) == 2}) for k, p in results.items()}
        diff = per["every month"] - per["once"]
        rows.append({"model (config defaults, untuned)": name, "ROC-AUC once": roc_auc_score(yh, results["once"]), "every 3 months": roc_auc_score(yh, results["every 3 months"]),
                     "every month": roc_auc_score(yh, results["every month"]),
                     "weighted ROC-AUC once": customer_report(yh, results["once"], 0.5, X.iloc[ho][config["data"]["customer_column"]], ctx["counts"], 10)["roc_auc_weighted"],
                     "weighted ROC-AUC monthly": customer_report(yh, results["every month"], 0.5, X.iloc[ho][config["data"]["customer_column"]], ctx["counts"], 10)["roc_auc_weighted"],
                     "monthly - once per month: mean": diff.mean(), "better in": f"{(diff > 0).sum()}/{len(diff)}", "paired t p": stats.ttest_rel(per['every month'], per['once']).pvalue})
        print(rows[-1], flush=True)
    pd.set_option("display.width", 300)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
