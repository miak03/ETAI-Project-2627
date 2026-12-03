"""
predict: batch prediction for test.csv with the saved models (run `train` first; this never retrains).

    python main.py predict
    python main.py predict --walk-forward      # PENDING TA APPROVAL, off by default (config walk_forward.enabled)

Writes:
  - results/<prefix>_VersionNN.csv     the Kaggle submission (ID, repeat_purchase_90d), next free version
  - output.spend_predictions           ID, repeat_purchase_90d, spend_next_90d for the predicted returners, and (saved regressor with a conformal block)
                                       spend_lower / spend_upper: the conformal interval (config conformal.level, 80%) of that spend
"""
from src.data import load_data
from src.drift import alarm_list, drift_lines
from src.predict import load_models, model_inputs, predict_purchases, spend_intervals
from src.results import next_submission_path


def add_arguments(parser) -> None:
    parser.add_argument("--walk-forward", action="store_true",
                        help="PENDING TA APPROVAL: predict test.csv month by month with models retrained on the rows (and rebuilt labels) available "
                             "at each month start; needs walk_forward.enabled: true in the config; writes a candidate file, never the official one")


def run_walk_forward(config: dict) -> None:
    """Walk-forward candidate predictions (src/walk_forward.py): a NEW file in results/, never an official Version file."""
    from pathlib import Path

    import pandas as pd

    from src.walk_forward import predict_test_walk_forward

    wf, output, data_config = config.get("walk_forward", {}), config["output"], config["data"]
    if not wf.get("enabled", False):
        raise SystemExit("Walk-forward prediction is switched off (config walk_forward.enabled: false): it is pending the TA's approval. "
                         "Set walk_forward.enabled to true in a copy of the config to produce the candidate file.")
    classifier, regressor = load_models(config)
    result = predict_test_walk_forward(config, classifier, regressor, wf.get("step_months", 1), wf.get("reestimate_threshold", False))
    target, spend, id_col = data_config["target"], config["regression"]["target"], data_config["id_column"]
    results_dir = Path(output["results_dir"])
    path = results_dir / wf.get("candidate_file", "ATI_Group_17_WalkForward_candidate.csv")
    spend_path = results_dir / wf.get("spend_candidate_file", "spend_predictions_WalkForward_candidate.csv")
    for p in (path, spend_path):
        if "_Version" in p.name or p == Path(output["spend_predictions"]):
            raise SystemExit(f"{p} would overwrite an official output: choose another file name (walk_forward.candidate_file)")
    results_dir.mkdir(parents=True, exist_ok=True)
    submission = result[[id_col]].assign(**{target: result["decision"]})
    submission.to_csv(path, index=False)
    returners = result[result["decision"] == 1]
    returners[[id_col]].assign(**{target: 1, spend: returners["spend"]}).to_csv(spend_path, index=False)
    print(f"\nWalk-forward candidate: {len(result)} purchases, {len(returners)} predicted to return ({len(returners) / len(result):.1%}), {result.window_start.nunique()} retrainings")
    print(f"Candidate submission (NOT official, pending TA approval): {path}")
    print(f"Candidate spend predictions: {spend_path}")
    versions = sorted(results_dir.glob(f"{output['submission_prefix']}_Version*.csv"))
    if versions:
        latest = pd.read_csv(versions[-1])
        merged = submission.merge(latest, on=id_col, suffixes=("", "_official"))
        print(f"Differs from the newest official file ({versions[-1].name}) in {int((merged[target] != merged[target + '_official']).sum())} of {len(merged)} rows")


def run(args, config: dict) -> None:
    if getattr(args, "walk_forward", False):
        return run_walk_forward(config)
    data_config, output = config["data"], config["output"]
    id_col, target, spend = data_config["id_column"], data_config["target"], config["regression"]["target"]

    classifier, regressor = load_models(config)
    test = load_data(data_config["test_path"])
    pred = predict_purchases(test, config, classifier, regressor)

    submission_path = next_submission_path(output["results_dir"], output["submission_prefix"])
    pred[[id_col, target]].to_csv(submission_path, index=False)
    returners = pred[pred[target] == 1].copy()
    lower, upper = spend_intervals(test, config, regressor)           # the conformal interval of the saved regressor (None for an older one)
    columns = [id_col, target, spend]
    if lower is not None:
        returners["spend_lower"], returners["spend_upper"] = lower[returners.index], upper[returners.index]     # the interval is for the spend file only,
        columns += ["spend_lower", "spend_upper"]                                                               # never for the Kaggle submission
    returners[columns].to_csv(output["spend_predictions"], index=False)

    print(f"classifier: {classifier['model']} (threshold {classifier['threshold']:.4f}, trained {classifier['trained_at']})")
    print(f"regressor:  {regressor['model']} (trained {regressor['trained_at']})")
    print(f"{len(pred)} purchases: {len(returners)} predicted to return ({len(returners) / len(pred):.1%}), "
          f"expected spend median {returners[spend].median():.0f} EUR")
    print(f"Kaggle submission:  {submission_path}")
    print(f"Spend predictions:  {output['spend_predictions']}")
    if classifier.get("drift_reference"):
        print()
        for line in drift_lines(classifier["drift_reference"], model_inputs(test, config)[1], float(pred[target].mean()), alarm_features=alarm_list(config)):
            print(line)
    else:
        print("\n(Drift check skipped: the saved classifier has no drift reference; retrain it with python main.py train --task classification.)")

