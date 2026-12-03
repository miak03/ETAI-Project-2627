"""A8: which config.yaml keys does the code actually read? Runs the main code paths on a config that records every read.

    python reports/experiments/config_usage.py

Covers setup / assessment of a classifier and a regressor (tuning, CV, thresholds, customer report), the model / data helpers, selection and the history
settings (the config hash reads whole sections, so it is not tracked). Keys read only by commands that are too slow to run here (explain, ensemble, walk-forward, calibration command, dashboard) are
searched for in the source afterwards, by their dotted name.
"""
import copy
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import yaml

READ = set()


class Tracked(dict):
    def __init__(self, data, path=""):
        super().__init__({k: Tracked.wrap(v, f"{path}{k}.") for k, v in data.items()})
        self._path = path

    @staticmethod
    def wrap(v, path):
        if isinstance(v, dict):
            return Tracked(v, path)
        if isinstance(v, list):
            return [Tracked.wrap(x, path) for x in v]
        return v

    def __getitem__(self, k):
        READ.add(self._path + str(k))
        return super().__getitem__(k)

    def get(self, k, default=None):
        READ.add(self._path + str(k))
        return super().get(k, default)

    def __contains__(self, k):
        READ.add(self._path + str(k))
        return super().__contains__(k)

    def items(self):                        # iterating a whole block (e.g. **config["preprocessing"]) reads every key of it
        for k in super().keys():
            READ.add(self._path + str(k))
        return super().items()

    def __iter__(self):
        for k in super().keys():
            READ.add(self._path + str(k))
        return super().__iter__()

    def keys(self):
        for k in super().keys():
            READ.add(self._path + str(k))
        return super().keys()


def leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("params",):
            yield from leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def main():
    raw = yaml.safe_load((ROOT / "config.yaml").read_text())
    small = copy.deepcopy(raw)
    small["tuning"]["n_trials"] = 2
    small["regression"]["tuning"]["n_trials"] = 2
    config = Tracked(small)
    from src.experiment import assess_classifier, assess_regressor, setup_classification, setup_regression
    from src.history import settings
    from src.selection import select_model
    settings(config)
    ctx = setup_classification(config)
    r1 = assess_classifier(ctx, "logistic_regression", log=lambda *a: None)
    ctx2 = setup_regression(config)
    r2 = assess_regressor(ctx2, "linear_regression", log=lambda *a: None)
    select_model([r1], config["selection"], "classification", "x")
    unread = [p for p in leaves(raw) if not any(p == r or p.startswith(r + ".") or r.startswith(p + ".") for r in READ if r)]
    exact_unread = [p for p in leaves(raw) if p not in READ]
    src = "".join(f.read_text() for f in list(ROOT.joinpath("src").rglob("*.py")) + [ROOT / "app" / "dashboard.py", ROOT / "main.py"])
    print("keys not read by the paths run here, and where else their last name appears in src/ app/ main.py:")
    for p in exact_unread:
        if p.startswith(("models.", "regression.models.", "tuning.search_spaces", "regression.tuning.search_spaces", "ensemble.preprocessing", "explain.groups")):
            continue
        last = p.split(".")[-1]
        hits = len(re.findall(r"""["']%s["']""" % re.escape(last), src))
        print(f"  {p:55s} literal \"{last}\" in code: {hits}")


if __name__ == "__main__":
    main()
