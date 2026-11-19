"""Persist models and comparison tables to disk (prediction lives in main.py's deploy step)."""
import joblib
import pandas as pd


def save_model(pipeline, path: str):
    """Save a fitted pipeline to `path` with joblib, so deploy can reload it without retraining."""
    joblib.dump(pipeline, path)


def load_model(path: str):
    """Load a pipeline previously written by `save_model`."""
    return joblib.load(path)


def save_comparison(comparison: pd.DataFrame, path: str):
    """Write a model-comparison table (one row per model, mean ± std per metric) to CSV."""
    comparison.to_csv(path)
