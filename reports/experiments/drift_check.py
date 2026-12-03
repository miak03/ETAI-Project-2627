"""B3: drift of test.csv against the training data (reports/DRIFT.md).

    python reports/experiments/drift_check.py [path/to/config.yaml]     # default: the config's classifier bundle (needs a drift_reference)

PSI of every feature the saved classifier uses (training deciles stored at train time) for test.csv, for the test period by quarter, and for the hold-out part of the
training data; the share of predicted returners against the training base rate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.data import load_data
from src.drift import alarm_list, drift_lines, drift_table
from src.predict import load_models, model_inputs, predict_purchases


def main():
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "config.yaml"))
    classifier, regressor = load_models(config)
    reference = classifier["drift_reference"]
    test = load_data(config["data"]["test_path"])
    rows, X = model_inputs(test, config)
    pred = predict_purchases(test, config, classifier, regressor)
    target = config["data"]["target"]
    print(f"classifier {classifier['model']}; reference from {reference['rows']} training rows; training return rate {reference['base_rate']:.3f}; "
          f"predicted share on the training part {reference['predicted_share']:.3f}")
    alarm = alarm_list(config)
    print("\n".join(drift_lines(reference, X, float(pred[target].mean()), top=40, alarm_features=alarm)))
    table = drift_table(reference, X, alarm)
    print("\nbehaviour features (decide the alarm), test.csv:")
    print(table[table.alarm].drop(columns='alarm').to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nhistory / calendar / profile features (expected to grow over time, not used for the alarm), test.csv:")
    print(table[~table.alarm].drop(columns='alarm').to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    dates = pd.to_datetime(rows[config["data"]["date_column"]]).reset_index(drop=True)
    quarter = dates.dt.to_period("Q").astype(str)
    print("\nPSI by quarter of the test period (rows, features >= 0.1 moderate, >= 0.25 large among the behaviour features, largest PSI, mean PSI, predicted returners):")
    for q in sorted(quarter.unique()):
        m = (quarter == q).to_numpy()
        t = drift_table(reference, X[m], alarm)
        t = t[t.alarm]
        print(f"  {q}: {int(m.sum()):4d} rows  moderate {int((t.status == 'moderate').sum()):2d}  large {int((t.status == 'large').sum()):2d}  max {t.psi.max():.2f} ({t.feature.iloc[0]})  mean {t.psi.mean():.3f}  "
              f"predicted returners {pred[target][m].mean():.1%}")
    print("\nlargest shifts in plain words (mean of the feature, training vs test):")
    from src.data import classification_xy, load_training_data
    train, _ = load_training_data(config)
    Xtr, ytr, _ = classification_xy(train, config)
    for f in table.feature.head(8):
        if pd.api.types.is_numeric_dtype(Xtr[f]):
            print(f"  {f:30s} train median {Xtr[f].median():12,.2f}   test median {X[f].median():12,.2f}   missing {Xtr[f].isna().mean():.1%} -> {X[f].isna().mean():.1%}")
        else:
            print(f"  {f:30s} train mode {Xtr[f].mode().iloc[0]!s:30.30}   test mode {X[f].mode().iloc[0]!s:30.30}")


if __name__ == "__main__":
    main()
