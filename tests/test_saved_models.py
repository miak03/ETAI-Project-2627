"""The committed models (models/) match the committed config.yaml, so a fresh clone reuses them instead of retraining."""
import copy
from pathlib import Path

from src.commands.train import models_status
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = load_config(str(ROOT / "config.yaml"))
    for key in ("classifier_path", "regressor_path"):
        config["output"][key] = str(ROOT / config["output"][key])
    return config


def test_the_committed_models_are_up_to_date_with_the_committed_config():
    assert models_status(_config()) == (True, "")


def test_a_change_of_a_model_setting_still_makes_the_saved_models_stale():
    changed = copy.deepcopy(_config())
    changed["cv"]["gap_days"] += 1
    up_to_date, why = models_status(changed)
    assert not up_to_date and "different config" in why


def test_only_train_writes_the_saved_models():
    """The committed models are the ones behind the submission: explain, calibration, evaluate, predict... only read them."""
    writers = sorted(str(path.relative_to(ROOT)) for folder in ("src", "app") for path in (ROOT / folder).rglob("*.py")
                     if "save_model(" in path.read_text(encoding="utf-8") or "joblib.dump(" in path.read_text(encoding="utf-8"))
    assert writers == ["src/commands/train.py", "src/results.py"]
