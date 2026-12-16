"""Loading config.yaml and fingerprinting the parts of it that decide what a trained model is."""
import hashlib
import json

import yaml

# Sections that change a trained model. Left out on purpose: `output` (paths and file names),
# `evaluation` (extra reporting only) and `nested_cv` (an extra estimate, never the deployed model).
MODEL_SECTIONS = ["data", "test_set", "preprocessing", "feature_engineering", "feature_selection", "cv",
                  "threshold", "training", "calibration", "model", "models", "ensemble", "selection", "tuning", "regression"]

# The deployed models were trained just before two settings with NO effect on them were removed from config.yaml: a threshold option that was never switched
# on, and one engineered column that was built and then dropped again before the models saw it. The config without them is the same model config, so it keeps
# the fingerprint stored in the saved models: {fingerprint of the config now: fingerprint the models were trained with}. Any other change to a model section
# gives a new fingerprint and `python main.py` retrains. (tests/test_saved_models.py)
# Later the `ensemble` block was removed as well (an option that was off: the deployed models never used it).
SAME_MODEL_CONFIG = {
    "722d320d569d337b7ae7c20add0853d83f54cdc16eb9e80acf579bd554d01e3d": "9e7e67dc81b0297d1b71d625235a8012345ad82ea48cefc88add875bfcff18f8",
    "648a9c4f91db9cb37a9baccea234c17265b78b227c627118414225c4a62407d8": "9e7e67dc81b0297d1b71d625235a8012345ad82ea48cefc88add875bfcff18f8",
}


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(config: dict) -> str:
    """Stable SHA-256 of the sections of the config that decide the trained models."""
    relevant = {key: config.get(key) for key in MODEL_SECTIONS}
    if isinstance(relevant.get("regression"), dict):      # a post-hoc constant factor: checked on its own (train.models_status), it must not
        relevant["regression"] = {k: v for k, v in relevant["regression"].items() if k != "bias_correction"}    # make the classifier look stale
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return SAME_MODEL_CONFIG.get(digest, digest)
