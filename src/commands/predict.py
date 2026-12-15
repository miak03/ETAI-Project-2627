"""
predict: batch prediction for test.csv with the saved models (run `train` first; this never retrains).

    python main.py predict

Writes:
  - results/<prefix>_VersionNN.csv     the Kaggle submission (ID, repeat_purchase_90d), next free version
  - output.spend_predictions           the official regression file: exactly ID, repeat_purchase_90d, spend_next_90d for the predicted returners
  - output.spend_predictions_detailed  the same rows, plus (saved regressor with a conformal block)
                                       spend_lower / spend_upper: the conformal interval (config conformal.level, 80%) of that spend,
                                       reason_1 .. reason_3: the three largest SHAP contributions of the classifier for that purchase
                                       (not written when the classifier is an ensemble). None of these extra columns goes into the submission or the official file.
"""
from src.data import load_data
from src.drift import alarm_list, drift_lines
from src.explain import ModelExplainer, background_rows, reason_columns
from src.predict import load_models, model_inputs, predict_purchases, spend_intervals
from src.results import next_submission_path


def add_arguments(parser) -> None:
    pass


def run(args, config: dict) -> None:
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
    if len(returners) and classifier["model"] != "ensemble":     # SHAP needs one model; again the spend file only
        cfg = config.get("explain", {})
        explainer = ModelExplainer(classifier, background_rows(config, "classification", cfg.get("background_size", 200), cfg.get("seed", 42)))
        why = reason_columns(explainer.explain(model_inputs(test, config)[1].iloc[returners.index]))
        for column in why.columns:
            returners[column] = why[column].to_numpy()
            columns.append(column)
    returners[[id_col, target, spend]].to_csv(output["spend_predictions"], index=False)      # the official file: exactly the three columns of the brief
    returners[columns].to_csv(output["spend_predictions_detailed"], index=False)           # with the 80% range and the reasons

    print(f"classifier: {classifier['model']} (threshold {classifier['threshold']:.4f}, trained {classifier['trained_at']})")
    print(f"regressor:  {regressor['model']} (trained {regressor['trained_at']})")
    print(f"{len(pred)} purchases: {len(returners)} predicted to return ({len(returners) / len(pred):.1%}), "
          f"expected spend median {returners[spend].median():.0f} EUR")
    print(f"Kaggle submission:  {submission_path}")
    print(f"Spend predictions:  {output['spend_predictions']} (detailed, with range and reasons: {output['spend_predictions_detailed']})")
    if classifier.get("drift_reference"):
        print()
        for line in drift_lines(classifier["drift_reference"], model_inputs(test, config)[1], float(pred[target].mean()), alarm_features=alarm_list(config)):
            print(line)
    else:
        print("\n(Drift check skipped: the saved classifier has no drift reference; retrain it with python main.py train --task classification.)")

