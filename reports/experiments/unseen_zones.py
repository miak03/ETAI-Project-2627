"""Task B check: how much does the deployed model depend on commercial_zone, and how many test rows have an unseen zone.

    python reports/experiments/unseen_zones.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config
from src.data import load_data, load_scoring_data, load_training_data
from src.explain import ModelExplainer, background_rows, feature_names, scoring_X


def main():
    config = load_config("config.yaml")
    out = {}
    for task in ("classification", "regression"):
        bundle = joblib.load(config["output"]["classifier_path" if task == "classification" else "regressor_path"])
        explainer = ModelExplainer(bundle, background_rows(config, task, config["explain"]["background_size"], config["explain"]["seed"]))
        ex = explainer.explain(scoring_X(load_data(config["data"]["test_path"]), config))
        inputs = feature_names(bundle["pipeline"])
        table = pd.DataFrame({"feature": ex.model_names, "mean_abs_shap": np.abs(ex.model_values).mean(0)})
        table["share"] = table.mean_abs_shap / table.mean_abs_shap.sum()
        table = table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        table["rank"] = table.index + 1
        print(f"\n=== {task}: {bundle['model']}, {len(inputs)} model inputs; commercial_zone an input: {'commercial_zone' in inputs} ===")
        print(table.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        for f in ("commercial_zone", "commercial_region"):
            row = table[table.feature == f]
            print(f, "->", "not a model input (SHAP = 0)" if row.empty else f"rank {int(row['rank'].iloc[0])} of {len(table)}, share {row.share.iloc[0]:.2%}")
        out[task] = table
    train, _ = load_training_data(config)
    test = load_scoring_data(load_data(config["data"]["test_path"]), config)
    seen = set(train["commercial_zone"].dropna())
    unseen = test["commercial_zone"].notna() & ~test["commercial_zone"].isin(seen)
    counts = train["commercial_zone"].value_counts()
    print("\ntraining zones and rows:", counts.to_dict())
    print("test zones and rows:", test["commercial_zone"].value_counts().to_dict())
    print(f"test rows in a zone never seen in training: {int(unseen.sum())} of {len(test)} ({unseen.mean():.1%}); distinct unseen zones: {test.loc[unseen, 'commercial_zone'].nunique()}")
    regions = set(train["commercial_region"].dropna())
    r = test.loc[unseen, "commercial_region"]
    print(f"of those rows: region seen in training {int(r.isin(regions).sum())}, region missing {int(r.isna().sum())}, region unseen {int((r.notna() & ~r.isin(regions)).sum())}")


if __name__ == "__main__":
    main()
