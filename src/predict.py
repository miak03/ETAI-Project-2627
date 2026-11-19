"""Prediction: load the trained models and score the batch data (called by main.py).

Loads the classifier, regressor and threshold saved by the training pipeline, applies the same
cleaning / join / feature engineering as training to the batch rows, and writes:

  - results/deploy_results.csv            ID, repeat_purchase_90d, spend_next_90d
  - results/<prefix>_VersionNN.csv        the versioned Kaggle submission (ID, repeat_purchase_90d)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import join_table, load_data
from src.features import add_date_features, add_features
from src.preprocessing import clean_data
from src.results import load_model


def models_ready(config: dict) -> bool:
    """True when both trained models and the threshold are already saved on disk."""
    output = config["output"]
    model_dir = Path(output["model_dir"])
    results_dir = Path(output["results_dir"])
    return (
        (model_dir / "best_model.joblib").exists()
        and (model_dir / "best_regressor.joblib").exists()
        and (results_dir / "threshold.txt").exists()
    )


def _prepare_test(config: dict):
    """Load the batch (test) rows and apply the same transforms used to build the training features.

    Returns (ids, test). `test` still carries the raw ID/customer/date columns: the model
    pipelines select only their own feature columns, so the extra columns are harmless.
    """
    data_config = config["data"]
    test = load_data(data_config["test_path"])
    ids = test[data_config["id_column"]]
    test = clean_data(test, data_config, drop_blank_rows=False)
    test = join_table(
        test,
        data_config.get("join_path"),
        data_config.get("join_key"),
        data_config.get("join_features", []),
    )
    test = add_date_features(test, data_config.get("date_column"))
    test = add_features(test, config.get("feature_engineering", []))
    return ids, test


def predict(config: dict) -> str:
    """Load the saved models and score the batch data: who returns and how much they spend.

    Writes `results/deploy_results.csv` (ID, repeat_purchase_90d, spend_next_90d) and the
    versioned Kaggle submission (ID, repeat_purchase_90d). Non-returners get an expected spend
    of 0. Returns the deploy results path.
    """
    data_config = config["data"]
    reg_cfg = config["regression"]
    output = config["output"]
    model_dir = Path(output["model_dir"])
    results_dir = Path(output["results_dir"])

    batch_path = Path(data_config["test_path"])
    if not batch_path.exists():
        raise FileNotFoundError(f"batch data not found: {batch_path}")

    classifier = load_model(model_dir / "best_model.joblib")
    regressor = load_model(model_dir / "best_regressor.joblib")
    threshold = float((results_dir / "threshold.txt").read_text().strip())

    ids, test = _prepare_test(config)

    prob = classifier.predict_proba(test)[:, 1]
    will_return = (prob >= threshold).astype(int)

    spend = np.zeros(len(test))
    returners = will_return == 1
    if returners.any():
        predicted = regressor.predict(test[returners])
        if reg_cfg.get("log_target", True):
            predicted = np.expm1(predicted)
        spend[returners] = predicted

    results_dir.mkdir(exist_ok=True)
    result = pd.DataFrame({
        data_config["id_column"]: ids,
        data_config["target"]: will_return,      # repeat_purchase_90d
        reg_cfg["target"]: spend,                # spend_next_90d
    })
    result_path = results_dir / "deploy_results.csv"
    result.to_csv(result_path, index=False)

    # Kaggle submission (ID, repeat_purchase_90d), next free version number.
    prefix = output.get("submission_prefix", "submission")
    existing = [
        int(m.group(1))
        for f in results_dir.glob(f"{prefix}_Version*.csv")
        if (m := re.search(r"_Version(\d+)", f.name))
    ]
    version = (max(existing) + 1) if existing else 1
    submission_path = results_dir / f"{prefix}_Version{version:02d}.csv"
    result[[data_config["id_column"], data_config["target"]]].to_csv(submission_path, index=False)

    n = len(test)
    n_returners = int(returners.sum())
    spend_median = result.loc[returners, reg_cfg["target"]].median()
    print(f"\nDeploy: {n} purchases -> {n_returners} returners ({n_returners / n:.1%})")
    print(f"Expected spend (returners): median {spend_median:.0f} EUR")
    print(f"Result:     {result_path}")
    print(f"Submission: {submission_path}")
    return str(result_path)
