"""The committed models (models/) are present, so a fresh clone predicts without retraining."""
from pathlib import Path

from src.commands.train import models_status
from src.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = load_config(str(ROOT / "config.yaml"))
    for key in ("classifier_path", "regressor_path"):
        config["output"][key] = str(ROOT / config["output"][key])
    return config


def test_the_committed_models_are_present():
    assert models_status(_config()) == (True, "")


def test_only_train_writes_the_saved_models():
    """The committed models are the ones behind the submission: explain, predict and client only read them."""
    writers = sorted(str(path.relative_to(ROOT)) for folder in ("src",) for path in (ROOT / folder).rglob("*.py")
                     if "save_model(" in path.read_text(encoding="utf-8") or "joblib.dump(" in path.read_text(encoding="utf-8"))
    assert writers == ["src/commands/train.py", "src/results.py"]
