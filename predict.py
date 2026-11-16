"""
Batch prediction for test.csv with the saved models (run train.py first; this never retrains).

    python predict.py

Writes:
  - results/<prefix>_VersionNN.csv     the Kaggle submission (ID, repeat_purchase_90d), next free version
  - output.spend_predictions           ID, repeat_purchase_90d, spend_next_90d for the predicted returners
"""
import argparse

from main import load_config
from src.data import load_data
from src.predict import load_models, predict_purchases
from src.results import next_submission_path


def main():
    parser = argparse.ArgumentParser(description="Predict test.csv with the saved models.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    data_config, output = config["data"], config["output"]
    id_col, target, spend = data_config["id_column"], data_config["target"], config["regression"]["target"]

    classifier, regressor = load_models(config)
    test = load_data(data_config["test_path"])
    pred = predict_purchases(test, config, classifier, regressor)

    submission_path = next_submission_path(output["results_dir"], output["submission_prefix"])
    pred[[id_col, target]].to_csv(submission_path, index=False)
    returners = pred[pred[target] == 1]
    returners[[id_col, target, spend]].to_csv(output["spend_predictions"], index=False)

    print(f"classifier: {classifier['model']} (threshold {classifier['threshold']:.4f}, trained {classifier['trained_at']})")
    print(f"regressor:  {regressor['model']} (trained {regressor['trained_at']})")
    print(f"{len(pred)} purchases: {len(returners)} predicted to return ({len(returners) / len(pred):.1%}), "
          f"expected spend median {returners[spend].median():.0f} EUR")
    print(f"Kaggle submission:  {submission_path}")
    print(f"Spend predictions:  {output['spend_predictions']}")


if __name__ == "__main__":
    main()
