"""The explain command's work: global and local SHAP plots, cross-checks and the summary tables."""
import numpy as np

from src.data import load_data
from src.explain import build_explainers, driver_table, scoring_X


def run(config: dict, classifier: dict, regressor: dict, out) -> None:
    explainers = build_explainers(config, classifier, regressor)
    X = scoring_X(load_data(config["data"]["test_path"]), config)
    for task, explainer in zip(("classification", "regression"), explainers):
        ex = explainer.explain(X)
        gap = np.abs(ex.base + ex.values.sum(1) - ex.output).max()
        print(f"\n{task}: {explainer.bundle['model']} explained on the {ex.scale} scale; max |base + sum(SHAP) - output| = {gap:.2g}")
        print(driver_table(ex, task).head(config["explain"]["n_top"]).to_string(index=False))
