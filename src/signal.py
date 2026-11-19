"""Flag columns that carry no predictive signal (noise) for the target."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder


def _encode(series: pd.Series) -> np.ndarray:
    """Encode a column to numeric so mutual information can be computed.

    Numeric columns pass through unchanged; categorical/text columns are label-encoded.
    """
    if series.dtype.kind in "biufc":
        return series.to_numpy(dtype=float)
    return LabelEncoder().fit_transform(series.astype(str))


def detect_noise(df: pd.DataFrame, data_config: dict, n_permutations: int = 30, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Rank features by mutual information (MI) with the target and flag the noise ones.

    For each feature, `n_permutations` shuffled copies of the column define a null distribution
    of MI. `p_value` is the share of null MIs >= the real one; a feature with `p_value > alpha`
    carries no more signal than a shuffled column, so it is flagged `is_noise` (this is how the
    decoy `random_noise` is caught).
    """
    target = data_config["target"]
    drop = data_config.get("drop_columns", [])
    features = [c for c in df.columns if c not in {target, *drop}]

    y = LabelEncoder().fit_transform(df[target].astype(str))
    rng = np.random.default_rng(seed)

    rows = []
    for col in features:
        xm = _encode(df[col])
        mask = ~np.isnan(xm)
        xm, ym = xm[mask, None], y[mask]

        mi = mutual_info_classif(xm, ym, random_state=seed)[0]
        null = [mutual_info_classif(rng.permutation(xm), ym, random_state=seed)[0]
                for _ in range(n_permutations)]
        p_value = (1 + sum(n >= mi for n in null)) / (1 + n_permutations)

        rows.append({"feature": col, "mi": round(mi, 4),
                     "null_mi": round(float(np.mean(null)), 4),
                     "p_value": round(p_value, 3), "is_noise": p_value > alpha})

    return (pd.DataFrame(rows)
            .sort_values("mi", ascending=False)
            .reset_index(drop=True))
