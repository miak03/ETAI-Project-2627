"""Run the simple training and evaluation pipeline with `python main.py`."""
import yaml

from src.data import load_data
from src.preprocessing import split_features_target, split_train_test

def load_config(path: str = "config.yaml") -> dict:
    """Read the settings from the YAML configuration file."""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    data = load_data(config["data"]["path"])
    X, y = split_features_target(data, config["data"])

    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

if __name__ == "__main__":
    main()
