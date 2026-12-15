"""Write a temporary copy of config.yaml whose outputs go to reports/_work/<name>/ (so the deployed models, the
Kaggle submissions and the scoreboard are never touched), with optional overrides.

    python reports/experiments/make_config.py derive_off data.derive_columns=[]
    python reports/experiments/make_config.py base                      # no override: same settings as config.yaml

Overrides are `dotted.key=<yaml value>`. The config is written to reports/_work/<name>/config.yaml.
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def make(name: str, overrides: list, base: str = "config.yaml") -> Path:
    config = yaml.safe_load((ROOT / base).read_text(encoding="utf-8"))
    work = ROOT / "reports" / "_work" / name
    work.mkdir(parents=True, exist_ok=True)
    config["output"].update(results_dir=str(work / "results"), scoreboard=str(work / "results" / "runs.csv"),
                            classifier_path=str(work / "classifier.joblib"), regressor_path=str(work / "regressor.joblib"),
                            spend_predictions=str(work / "results" / "spend_predictions.csv"),
                            spend_predictions_detailed=str(work / "results" / "spend_predictions_detailed.csv"))
    for item in overrides:
        key, value = item.split("=", 1)
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = yaml.safe_load(value)
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2:]))
