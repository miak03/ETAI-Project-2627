"""
client: for one new purchase, will the customer buy again within 90 days, and how much
will they spend? Uses the saved models (run `train` first; this never retrains).

    python main.py client --id 10000006                  # a purchase from test.csv, by its ID
    python main.py client --file new_purchase.csv        # purchase(s) in a CSV with the columns of test.csv
    python main.py client --json '{"customer_id": 519184, "Total Bruto": 582.05, ...}'

Columns the purchase doesn't provide are treated as missing (a brand-new customer has no history),
so the same command works for new and returning customers.
"""
import json

import pandas as pd

from src.data import load_data
from src.explain import build_explainers, reason_text, reasons, scoring_X
from src.predict import load_models, model_inputs, predict_purchases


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
    cleaned_rows = model_inputs(purchases, config)[0].reset_index(drop=True)
    X = scoring_X(purchases, config)
    clf_explainer, reg_explainer = build_explainers(config, classifier, regressor)
    clf_ex = clf_explainer.explain(X)
    reg_ex = reg_explainer.explain(X) if pred[target].any() else None

    for i, (_, row) in enumerate(pred.iterrows()):
        cleaned = cleaned_rows.iloc[i]
        history = cleaned.get("prior_purchase_count")
        kind = ("number of earlier purchases not given" if pd.isna(history)
                else "new customer" if history == 0 else f"returning customer, {int(history)} earlier purchases")
        purchase_id = cleaned.get(config["data"]["id_column"])
        pid = "unknown" if pd.isna(purchase_id) else int(purchase_id)
        print(f"\nPurchase {pid} ({kind})")
        verdict = "WILL return" if row[target] else "will NOT return"
        print(f"  probability of buying again within 90 days: {row['probability']:.1%} "
              f"(threshold {classifier['threshold']:.1%}) -> {verdict}")
        if row[target]:
            print(f"  expected spend in the next 90 days: {row[spend]:,.2f} EUR")
        else:
            print("  expected spend in the next 90 days: 0 EUR (not expected to return)")

        print(f"\n  why the decision (SHAP, {clf_ex.scale} scale):")
        for n, r in enumerate(reasons(clf_ex, i, 3), start=1):
            print(f"    {n}. {reason_text(r, clf_ex.scale, 'classification')}")
        if row[target] and reg_ex is not None:
            print(f"  why this spend (SHAP on the {reg_ex.scale} scale):")
            for n, r in enumerate(reasons(reg_ex, i, 3), start=1):
                print(f"    {n}. {reason_text(r, reg_ex.scale, 'regression')}")
