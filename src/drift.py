"""Drift alarm: the Population Stability Index (PSI) of every feature the model uses, between the training data and new data (reports/DRIFT.md).

At train time the saved classifier stores, for every kept feature, the decile bin edges of the training values and the share of rows per bin (numeric columns; the
share of missing values is its own bin) or the share per level (categorical columns, unseen levels = "other"), plus the training return rate. For new data:

    PSI = sum over bins of (new share - training share) * ln(new share / training share)

PSI < 0.1: stable; 0.1 to 0.25: moderate shift; >= 0.25: large shift (a common rule of thumb, from credit scoring).

The alarm verdict uses only the BEHAVIOUR features (config `drift.alarm_features`): the cumulative history features and the calendar features drift by
construction (customers get older, seasons differ), so they are shown but marked "not used for the alarm".
"""
import numpy as np
import pandas as pd

MODERATE, LARGE = 0.1, 0.25
EPSILON = 1e-4          # share used for an empty bin, so the logarithm is defined


def feature_reference(values: pd.Series, bins: int = 10) -> dict:
    """The training reference of one feature: decile edges and bin shares (numeric) or level shares (categorical)."""
    if pd.api.types.is_numeric_dtype(values):
        x = pd.to_numeric(values, errors="coerce")
        present = x.dropna().to_numpy()
        edges = np.unique(np.quantile(present, np.linspace(0, 1, bins + 1)[1:-1])) if len(present) else np.array([])
        counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
        shares = np.r_[counts, x.isna().sum()] / len(x)
        return {"type": "numeric", "edges": edges.tolist(), "shares": shares.tolist()}
    levels = values.fillna("missing").astype(str).value_counts(normalize=True)
    return {"type": "categorical", "levels": levels.index.tolist(), "shares": levels.to_numpy().tolist()}


def make_reference(X: pd.DataFrame, features: list, y=None, predicted_share=None) -> dict:
    """What the classifier bundle stores: the reference of every kept feature and the training return rate."""
    return {"features": {f: feature_reference(X[f]) for f in features if f in X.columns},
            "base_rate": None if y is None else float(np.mean(y)), "predicted_share": predicted_share, "rows": int(len(X))}


def _shares(reference: dict, values: pd.Series) -> np.ndarray:
    if reference["type"] == "numeric":
        x = pd.to_numeric(values, errors="coerce")
        present = x.dropna().to_numpy()
        edges = np.asarray(reference["edges"])
        counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
        return np.r_[counts, x.isna().sum()] / max(len(x), 1)
    levels = reference["levels"]
    v = values.fillna("missing").astype(str)
    known = np.array([(v == level).sum() for level in levels], dtype=float)
    return np.r_[known, len(v) - known.sum()] / max(len(v), 1)              # the last bin: levels not seen in training


def psi(reference: dict, values: pd.Series) -> float:
    """PSI of one feature between the stored training reference and new values."""
    expected = np.asarray(reference["shares"], dtype=float)
    if reference["type"] == "categorical":
        expected = np.r_[expected, 0.0]
    actual = _shares(reference, values)
    expected, actual = np.clip(expected, EPSILON, None), np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(value: float) -> str:
    return "large" if value >= LARGE else "moderate" if value >= MODERATE else "ok"


def alarm_list(config: dict | None) -> list | None:
    """The behaviour features of the config (`drift.alarm_features`); None = every feature counts."""
    return None if not config else (config.get("drift") or {}).get("alarm_features")


def drift_table(reference: dict, X_new: pd.DataFrame, alarm_features: list | None = None) -> pd.DataFrame:
    """PSI and status of every feature of the stored reference, largest first; `alarm` = the feature counts for the alarm verdict."""
    rows = [{"feature": f, "psi": psi(ref, X_new[f]), "type": ref["type"]} for f, ref in reference["features"].items() if f in X_new.columns]
    table = pd.DataFrame(rows, columns=["feature", "psi", "type"]).sort_values("psi", ascending=False).reset_index(drop=True)
    table["status"] = table["psi"].map(status)
    table["alarm"] = True if alarm_features is None else table["feature"].isin(alarm_features)
    return table


def drift_lines(reference: dict, X_new: pd.DataFrame, predicted_share: float | None = None, top: int = 8, alarm_features: list | None = None) -> list:
    """The short text alarm of `predict`: the verdict from the behaviour features (PSI >= 0.1 listed), a line on the history/calendar features, and the
    predicted-returner share against the training return rate."""
    table = drift_table(reference, X_new, alarm_features)
    behaviour, other = table[table.alarm], table[~table.alarm]
    flagged = behaviour[behaviour.status != "ok"]
    large = int((behaviour.status == "large").sum())
    lines = [f"Drift check (PSI, training vs these {len(X_new)} rows). Behaviour features ({len(behaviour)} of the {len(table)} the model uses): "
             f"{large} large (>= {LARGE}), {len(flagged) - large} moderate (>= {MODERATE}), {len(behaviour) - len(flagged)} stable"]
    if len(flagged):
        lines += [f"  {row.feature:30s} PSI {row.psi:6.3f}  {row.status}" for row in flagged.head(top).itertuples()]
        if len(flagged) > top:
            lines.append(f"  ... and {len(flagged) - top} more")
    if len(other):
        lines.append(f"  (history / calendar features, not used for the alarm: {int((other.status == 'large').sum())} large, "
                     f"{int((other.status == 'moderate').sum())} moderate of {len(other)}; they grow by construction as customers get older)")
    if large:
        lines.append("  -> large behaviour drift: check the model on recent data; in our walk-forward test retraining did not improve the tuned "
                     "model (reports/WALK_FORWARD.md).")
    elif len(flagged):
        lines.append("  -> moderate behaviour drift: keep an eye on it.")
    else:
        lines.append("  -> no behaviour drift in the inputs.")
    if predicted_share is not None and reference.get("base_rate") is not None:
        extra = "" if reference.get("predicted_share") is None else f"; the model predicted {reference['predicted_share']:.1%} returners on the training part"
        lines.append(f"Predicted returners {predicted_share:.1%} of these rows vs the training return rate {reference['base_rate']:.1%}{extra}")
    return lines
