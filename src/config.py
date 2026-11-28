"""Loading config.yaml and fingerprinting the parts of it that decide what a trained model is."""
import hashlib
import json

import yaml

# Sections that change a trained model. Left out on purpose: `output` (paths and file names),
# `evaluation` (extra reporting only) and `nested_cv` (an extra estimate, never the deployed model).
MODEL_SECTIONS = ["data", "test_set", "preprocessing", "feature_engineering", "feature_selection", "cv",
                  "threshold", "training", "calibration", "model", "models", "ensemble", "selection", "tuning", "regression"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(config: dict) -> str:
    """Stable SHA-256 of the sections of the config that decide the trained models."""
    relevant = {key: config.get(key) for key in MODEL_SECTIONS}
    if isinstance(relevant.get("regression"), dict):      # a post-hoc constant factor: checked on its own (train.models_status), it must not
        relevant["regression"] = {k: v for k, v in relevant["regression"].items() if k != "bias_correction"}    # make the classifier look stale
    return hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode("utf-8")).hexdigest()
