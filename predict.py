"""Batch-predict test.csv with the saved model and write the Kaggle submission."""
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.data import load_data
from src.features import add_features
from src.preprocessing import clean_data


def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    data_config = config["data"]
    output = config["output"]

    # Load the saved pipeline and the test set (no targets), keeping the IDs.
    model = joblib.load(Path(output["model_dir"]) / "best_model.joblib")
    test = load_data(data_config["test_path"])
    ids = test["ID"]

    # Clean without dropping rows (every test row needs a prediction) + feature engineering.
    test = clean_data(test, data_config, drop_blank_rows=False)
    test = add_features(test, config.get("feature_engineering", []))

    # Hard label (0/1), matching the sample_submission structure.
    y_pred = model.predict(test)
    # If the competition metric is ROC-AUC, submit probabilities instead:
    # y_pred = model.predict_proba(test)[:, 1]

    submission = pd.DataFrame({"ID": ids, "repeat_purchase_90d": y_pred})
    path = Path(output["results_dir"]) / "submission.csv"
    submission.to_csv(path, index=False)
    print(f"Saved {len(submission)} rows to {path}")


if __name__ == "__main__":
    main()
