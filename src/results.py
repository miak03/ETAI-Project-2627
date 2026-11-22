"""Writing things down: models, the per-run reports, the scoreboard and the Kaggle submission.

Two kinds of run output, as in the practical pipeline:
  - save_run():    the full human-readable report of one run, to results/run_<id>.txt;
  - save_scores(): one row per run appended to the scoreboard CSV, so every experiment's numbers
                   accumulate in one table you can sort and compare.
"""
import os
import re
from pathlib import Path

import joblib
import pandas as pd


def save_model(bundle, path) -> None:
    """Save a fitted model bundle (pipeline + threshold + metadata) with joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model(path):
    """Load a bundle saved by save_model; a clear error if `train` hasn't been run yet."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python main.py train --task <task>")
    return joblib.load(path)


def save_run(results_dir: str, run: str, report_text: str) -> str:
    """Write one run's full report to `results_dir/run_<run>.txt`. Returns the path."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_text)
    return path


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Append one run to the scoreboard CSV at `path` (created if needed) and return all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def scoreboard_text(runs: pd.DataFrame, task: str, metric: str, columns: list) -> str:
    """The runs of one task and selection metric, best first, as text."""
    same = runs[(runs["task"] == task) & (runs["metric"] == metric)]
    return (same.sort_values("mean", ascending=False)[columns]
            .rename(columns={"mean": metric})
            .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def next_submission_path(results_dir: str, prefix: str) -> Path:
    """results/<prefix>_VersionNN.csv with NN one above the highest existing version."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    existing = [int(m.group(1)) for f in results_dir.glob(f"{prefix}_Version*.csv")
                if (m := re.search(r"_Version(\d+)", f.name))]
    return results_dir / f"{prefix}_Version{(max(existing) + 1) if existing else 1:02d}.csv"


def cleaning_report(stats: dict) -> str:
    """What every cleaning rule changed, counted on the raw training data."""
    nonzero = lambda d: {k: v for k, v in d.items() if v} or "none"
    return "\n".join([
        f"raw rows: {stats['rows_in']}",
        f"exact duplicate rows dropped: {stats['duplicate_rows']}",
        f"blank rows dropped: {stats['blank_rows']}",
        f"rows after cleaning: {stats['rows_in'] - stats['duplicate_rows'] - stats['blank_rows']}",
        f"values recomputed from the row (inconsistent): {nonzero(stats['recomputed_values'])}",
        f"missing values filled from the row: {nonzero(stats['filled_values'])}",
        f"invalid values set to missing (row constraints): {nonzero(stats['invalid_values'])}",
        f"negative values set to missing: {nonzero(stats['negative_values'])}",
        f"missing values recovered from row identities: {nonzero(stats.get('derived_values', {}))}",
    ])
