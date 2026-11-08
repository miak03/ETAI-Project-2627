"""Persist results and models."""
import joblib
import pandas as pd


def save_model(pipeline, path: str):
    joblib.dump(pipeline, path)


def save_comparison(comparison: pd.DataFrame, path: str):
    comparison.to_csv(path)
