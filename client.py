"""
Client interface: for one new purchase, will the customer buy again within 90 days, and how much
will they spend? Uses the saved models (run train.py first; this never retrains).

    python client.py --id 10000006                  # a purchase from test.csv, by its ID
    python client.py --file new_purchase.csv        # purchase(s) in a CSV with the columns of test.csv
    python client.py --json '{"customer_id": 519184, "Total Bruto": 582.05, ...}'

Columns the purchase doesn't provide are treated as missing (a brand-new customer has no history),
so the same command works for new and returning customers.
"""
import argparse
import json

import pandas as pd

from main import load_config
from src.data import load_data
from src.predict import load_models, predict_purchases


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


def main():
    parser = argparse.ArgumentParser(description="Score one new purchase.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", type=int, help="ID of a purchase in test.csv")
    source.add_argument("--file", help="CSV with the purchase(s), columns as in test.csv")
    source.add_argument("--json", help="one purchase as a JSON object")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    classifier, regressor = load_models(config)
    purchases = read_purchase(args, config)
    pred = predict_purchases(purchases, config, classifier, regressor)

    target, spend = config["data"]["target"], config["regression"]["target"]
    for (_, row), (_, raw) in zip(pred.iterrows(), purchases.iterrows()):
        history = raw.get("prior_purchase_count")
        kind = "new customer" if pd.isna(history) or history == 0 else f"returning customer, {int(history)} earlier purchases"
        purchase_id, customer = raw.get(config["data"]["id_column"]), raw.get("customer_id")
        label = lambda v: "unknown" if pd.isna(v) else int(v)
        print(f"\nPurchase {label(purchase_id)} (customer {label(customer)}, {kind})")
        print(f"  probability of buying again within 90 days: {row['probability']:.1%}")
        print(f"  decision (threshold {classifier['threshold']:.2f}): {'WILL return' if row[target] else 'will NOT return'}")
        if row[target]:
            print(f"  expected spend in the next 90 days: {row[spend]:,.2f} EUR")
        else:
            print("  expected spend in the next 90 days: 0 EUR (not expected to return; candidate for an incentive)")


if __name__ == "__main__":
    main()
