"""Batch-predict test.csv with the saved model and write the Kaggle submission."""
import re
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

    # F1-optimal decision threshold fitted on training (default 0.5 if missing).
    threshold_path = Path(output["results_dir"]) / "threshold.txt"
    threshold = float(threshold_path.read_text().strip()) if threshold_path.exists() else 0.5

    # Hard label (0/1) at that threshold, matching the sample_submission structure.
    y_prob = model.predict_proba(test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    submission = pd.DataFrame({"ID": ids, "repeat_purchase_90d": y_pred})

    # Versioned filename (e.g. ETAI_Group_17_Version01.csv); auto-increments.
    prefix = output.get("submission_prefix", "submission")
    results_dir = Path(output["results_dir"])
    existing = [
        int(m.group(1))
        for f in results_dir.glob(f"{prefix}_Version*.csv")
        if (m := re.search(r"_Version(\d+)", f.name))
    ]
    version = (max(existing) + 1) if existing else 1
    path = results_dir / f"{prefix}_Version{version:02d}.csv"
    submission.to_csv(path, index=False)
    print(f"Saved {len(submission)} rows to {path}")


if __name__ == "__main__":
    main()
