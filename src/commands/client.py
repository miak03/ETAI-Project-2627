"""
client: for one new purchase, will the customer buy again within 90 days, and how much
will they spend? Uses the saved models (run `train` first; this never retrains).

    python main.py client --id 10000006                  # a purchase from test.csv, by its ID
    python main.py client --file new_purchase.csv        # purchase(s) in a CSV with the columns of test.csv
    python main.py client --json '{"customer_id": 519184, "Total Bruto": 582.05, ...}'

Columns the purchase doesn't provide are treated as missing (a brand-new customer has no history),
so the same command works for new and returning customers.
"""
import argparse
import json

import pandas as pd

from src.data import load_data
from src.explain import LOG_SPEND, PROBABILITY, build_explainers, reason_text, reasons, scoring_X, to_probability
from src.calibration import calibrated_threshold, format_probability_pair
from src.predict import calibrated_probability, load_models, predict_purchases


def read_purchase(args, config: dict) -> pd.DataFrame:
    """The purchase(s) to score, aligned to the columns of test.csv."""
    test = load_data(config["data"]["test_path"])
    if args.id is not None:
        rows = test[test[config["data"]["id_column"]] == args.id]
        if rows.empty:
            raise SystemExit(f"No purchase with ID {args.id} in {config['data']['test_path']}")
        return rows
    rows = load_data(args.file) if args.file else pd.DataFrame([json.loads(args.json)])
    return rows.reindex(columns=test.columns)    # missing columns -> NaN, extra columns dropped


def add_arguments(parser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", type=int, help="ID of a purchase in test.csv")
    source.add_argument("--file", help="CSV with the purchase(s), columns as in test.csv")
    source.add_argument("--json", help="one purchase as a JSON object")


def run(args, config: dict) -> None:
    classifier, regressor = load_models(config)
    purchases = read_purchase(args, config)
    pred = predict_purchases(purchases, config, classifier, regressor)

    target, spend = config["data"]["target"], config["regression"]["target"]
    explained = classifier["model"] != "ensemble"      # SHAP reasons need one model; the ensemble has several
    if explained:
        clf_explainer, reg_explainer = build_explainers(config, classifier, regressor)
        X = scoring_X(purchases, config)
        clf_ex = clf_explainer.explain(X)
        reg_ex = reg_explainer.explain(X) if pred[target].any() else None
    else:
        print("(the classifier is an ensemble of several models: no SHAP reasons are shown)")
    for i, ((_, row), (_, raw)) in enumerate(zip(pred.iterrows(), purchases.iterrows())):
        history = raw.get("prior_purchase_count")
        kind = "new customer" if pd.isna(history) or history == 0 else f"returning customer, {int(history)} earlier purchases"
        purchase_id, customer = raw.get(config["data"]["id_column"]), raw.get("customer_id")
        label = lambda v: "unknown" if pd.isna(v) else int(v)
        print(f"\nPurchase {label(purchase_id)} (customer {label(customer)}, {kind})")
        verdict = "WILL return" if row[target] else "will NOT return"
        if classifier.get("calibrator") is not None:
            p, t = format_probability_pair(float(calibrated_probability(classifier, row["probability"])), calibrated_threshold(classifier))
            at = "  (right at the threshold: at or above counts as returning)" if p == t else ""
            print(f"  probability of buying again within 90 days: {p} (threshold {t}) -> {verdict}{at}   [calibrated, {classifier['calibration']}]")
            print(f"    raw model score {row['probability']:.1%} vs raw threshold {classifier['threshold']:.1%}: the decision is taken on the raw score; "
                  "the calibrated pair above says the same")
        else:
            print(f"  probability of buying again within 90 days: {row['probability']:.1%} (threshold {classifier['threshold']:.1%}) -> {verdict}")
        if row[target]:
            print(f"  expected spend in the next 90 days: {row[spend]:,.2f} EUR")
        else:
            print("  expected spend in the next 90 days: 0 EUR (not expected to return; candidate for an incentive)")

        if not explained:
            continue
        average = float(to_probability(clf_ex.base[i], clf_ex.scale))
        print(f"  why the decision (SHAP, {clf_ex.scale} scale; the average purchase scores {average:.1%}):")
        for n, r in enumerate(reasons(clf_ex, i, 3), start=1):
            print(f"    {n}. {reason_text(r, clf_ex.scale, 'classification')}")
        if row[target]:
            print(f"  why this spend (SHAP on the {reg_ex.scale} scale; x1.00 = no effect on the spend):")
            for n, r in enumerate(reasons(reg_ex, i, 3), start=1):
                print(f"    {n}. {reason_text(r, reg_ex.scale, 'regression')}")

