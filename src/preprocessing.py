"""Simple data splitting and preprocessing helpers."""
import pandas as pd
from sklearn.model_selection import train_test_split

def split_features_target(df: pd.DataFrame, data_config: dict):
    """Separate the target column from the input features."""
    target = data_config["target"]
    drop_columns = data_config.get("drop_columns", [])

    y = df[target]
    X = df.drop(columns=[target, *drop_columns], errors="ignore")
    return X, y


def split_train_test(X, y, test_size: float, random_state: int):
    """Keep a stratified part of the data for a single final evaluation."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
