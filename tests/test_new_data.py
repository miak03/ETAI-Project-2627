"""Week 10: predicting new purchases safely (one row out per row in, clear errors, dirty values)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import check_new_data, load_scoring_data

CONFIG = yaml.safe_load(open("config.yaml"))
TEST = CONFIG["data"]["test_path"]


def _rows(n=8):
    return pd.read_csv(TEST).head(n)


def test_text_in_a_numeric_column_becomes_a_gap(tmp_path):
    lines = _rows().to_csv(index=False).splitlines()
    header = lines[0].split(",")
    cells = lines[1].split(",")
    cells[header.index("Total Bruto")] = "?"                 # what a dirty export looks like
    lines[1] = ",".join(cells)
    path = tmp_path / "new.csv"
    path.write_text("\n".join(lines))
    raw = pd.read_csv(path)
    assert not pd.api.types.is_numeric_dtype(raw["Total Bruto"])
    checked = check_new_data(raw, CONFIG)
    assert pd.api.types.is_numeric_dtype(checked["Total Bruto"])
    assert np.isnan(checked["Total Bruto"].iloc[0]) and checked["Total Bruto"].iloc[1:].notna().all()


def test_missing_column_gives_a_clear_message():
    with pytest.raises(ValueError, match="missing 1 column.*spend_90d"):
        check_new_data(_rows().drop(columns=["spend_90d"]), CONFIG)


def test_no_row_is_dropped():
    raw = _rows()
    raw = pd.concat([raw, raw.iloc[[2]]], ignore_index=True)      # the same purchase twice
    raw.loc[3, "prior_purchase_count"] = np.nan                    # history unknown
    assert len(load_scoring_data(raw, CONFIG)) == len(raw)


@pytest.mark.skipif(not Path(CONFIG["output"]["classifier_path"]).exists(), reason="models not trained")
def test_rows_out_equal_rows_in():
    from src.predict import load_models, predict_purchases
    classifier, regressor = load_models(CONFIG)
    raw = _rows()
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True).astype({"Total Bruto": object})
    raw.loc[1, "Total Bruto"] = "?"
    try:
        out = predict_purchases(raw, CONFIG, classifier, regressor)
    except ValueError as error:
        if "columns are missing" in str(error):
            pytest.skip("the saved models predate the current model inputs (retrain with python main.py --retrain)")
        raise
    assert len(out) == len(raw) and out["probability"].notna().all()


@pytest.mark.skipif(not Path(CONFIG["output"]["classifier_path"]).exists(), reason="models not trained")
def test_client_accepts_text_where_a_number_is_expected(capsys):
    import argparse

    from src.commands import client
    args = argparse.Namespace(id=None, file=None, json='{"customer_id": 519184, "Total Bruto": "?", "prior_purchase_count": "n/a"}',
                              history=None, since=None)
    client.run(args, CONFIG)
    assert "number of earlier purchases not given" in capsys.readouterr().out
