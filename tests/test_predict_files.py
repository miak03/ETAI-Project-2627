"""The two files `predict` writes, in a temporary folder: the Kaggle submission stays two columns; the official spend file has the three columns of the brief, the detailed one carries the range and the reasons."""
import argparse
import copy
import re
from pathlib import Path

import pandas as pd
import pytest

from src.commands import predict
from src.commands.train import models_status
from src.config import load_config

CONFIG = load_config("config.yaml")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    if not models_status(CONFIG)[0]:
        pytest.skip("the saved models are missing or stale")
    folder = tmp_path_factory.mktemp("predict")
    config = copy.deepcopy(CONFIG)
    pd.read_csv(config["data"]["test_path"]).head(40).to_csv(folder / "rows.csv", index=False)
    config["data"]["test_path"] = str(folder / "rows.csv")
    config["output"]["results_dir"] = str(folder / "results")
    config["output"]["spend_predictions"] = str(folder / "spend.csv")
    config["output"]["spend_predictions_detailed"] = str(folder / "spend_detailed.csv")
    (folder / "results").mkdir()
    official = Path(CONFIG["output"]["spend_predictions"])
    before = official.read_bytes() if official.exists() else None
    predict.run(argparse.Namespace(), config)
    assert before is None or official.read_bytes() == before          # the official file is not touched by this test
    submission, = (folder / "results").glob("*.csv")
    return pd.read_csv(submission), pd.read_csv(folder / "spend_detailed.csv"), pd.read_csv(folder / "spend.csv")


def test_the_kaggle_file_has_exactly_the_two_submission_columns(files):
    submission, _, _ = files
    assert list(submission.columns) == ["ID", "repeat_purchase_90d"] and len(submission) == 40


def test_the_spend_file_gives_three_reasons_per_predicted_returner(files):
    submission, spend, _ = files
    assert list(spend.columns) == ["ID", "repeat_purchase_90d", "spend_next_90d", "spend_lower", "spend_upper", "reason_1", "reason_2", "reason_3"]
    assert len(spend) == int(submission["repeat_purchase_90d"].sum()) > 0
    pattern = re.compile(r"^.+ \(([+-]\d+\.\d\d) log-odds\)$")
    for row in spend[["reason_1", "reason_2", "reason_3"]].itertuples(index=False):
        sizes = [abs(float(pattern.match(reason).group(1))) for reason in row]
        assert sizes == sorted(sizes, reverse=True) and len({reason.split(" (")[0] for reason in row}) == 3


def test_the_official_spend_file_has_exactly_the_three_columns_of_the_brief(files):
    submission, detailed, official = files
    assert list(official.columns) == ["ID", "repeat_purchase_90d", "spend_next_90d"]
    assert official.equals(detailed[["ID", "repeat_purchase_90d", "spend_next_90d"]]) and len(official) == int(submission["repeat_purchase_90d"].sum())
