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
from src.history import describe, first_time_buyers, history_lines, load_history_table, purchase_from_row, settings
from src.explain import ModelExplainer, background_rows, build_explainers, reason_text, reasons, scoring_X, to_probability
from src.calibration import calibrated_threshold, format_probability_pair
from src.predict import calibrated_probability, load_models, model_inputs, predict_purchases, spend_intervals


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
    parser.add_argument("--history", default=None, metavar="N|all", help="purchases of the customer to list: the last N (default: history.default_last_n) or all")
    parser.add_argument("--since", type=int, default=None, metavar="YEAR", help="list only the customer's purchases from this year on")


def run(args, config: dict) -> None:
    classifier, regressor = load_models(config)
    purchases = read_purchase(args, config)
    pred = predict_purchases(purchases, config, classifier, regressor)

    target, spend = config["data"]["target"], config["regression"]["target"]
    X = scoring_X(purchases, config)
    spend_low, spend_high = spend_intervals(purchases, config, regressor)
    interval_level = (regressor.get("conformal") or {}).get("level")
    cleaned_rows = model_inputs(purchases, config)[0].reset_index(drop=True)
    cfg_history = settings(config)
    last_n = None if args.history == "all" else (int(args.history) if args.history else cfg_history["default_last_n"])
    if args.since is not None and args.history is None:
        last_n = None                        # --since alone lists every purchase from that year on
    history_table, firsts = load_history_table(config), first_time_buyers(config)
    explained = classifier["model"] != "ensemble"      # SHAP decision reasons need one classifier; the ensemble has several
    if explained:
        clf_explainer, reg_explainer = build_explainers(config, classifier, regressor)
        clf_ex = clf_explainer.explain(X)
    else:
        print("(the classifier is an ensemble of several models: no SHAP reasons for the decision; the spend reasons are shown)")
        cfg = config.get("explain", {})
        reg_explainer = ModelExplainer(regressor, background_rows(config, "regression", cfg.get("background_size", 200), cfg.get("seed", 42)))
    reg_ex = reg_explainer.explain(X) if pred[target].any() else None
    for i, (_, row) in enumerate(pred.iterrows()):
        cleaned = cleaned_rows.iloc[i]       # text in a numeric column ("?") is already a missing value here
        history = cleaned.get("prior_purchase_count")
        kind = ("number of earlier purchases not given" if pd.isna(history)
                else "new customer" if history == 0 else f"returning customer, {int(history)} earlier purchases")
        purchase_id, customer = cleaned.get(config["data"]["id_column"]), cleaned.get("customer_id")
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
            interval = "" if spend_low is None else f"  (interval for the spend of a returning customer, {interval_level:.0%}: {spend_low[i]:,.0f} - {spend_high[i]:,.0f} EUR)"
            print(f"  expected spend in the next 90 days: {row[spend]:,.2f} EUR{interval}")
        else:
            print("  expected spend in the next 90 days: 0 EUR (not expected to return; candidate for an incentive)")

        decision_reasons = ([f"{n}. {reason_text(r, clf_ex.scale, 'classification')}" for n, r in enumerate(reasons(clf_ex, i, 3), start=1)]
                            if explained else [])
        desc = describe(history_table, firsts, purchase_from_row(cleaned_rows.iloc[i], config), cfg_history)
        print("\n  Purchase history of this customer")
        high_volume_new = desc["kind"] == "new" and desc.get("high_volume")
        for line in history_lines(desc, last_n=last_n, since_year=args.since, reason_lines=decision_reasons if high_volume_new else None):
            print("    " + line)
        if explained and not high_volume_new:    # (for a high-volume first purchase the reasons are in the block above)
            average = float(to_probability(clf_ex.base[i], clf_ex.scale))
            print(f"\n  why the decision (SHAP, {clf_ex.scale} scale; the average purchase scores {average:.1%}):")
            for line in decision_reasons:
                print(f"    {line}")
        if row[target]:
            print(f"  why this spend (SHAP on the {reg_ex.scale} scale; x1.00 = no effect on the spend):")
            for n, r in enumerate(reasons(reg_ex, i, 3), start=1):
                print(f"    {n}. {reason_text(r, reg_ex.scale, 'regression')}")

