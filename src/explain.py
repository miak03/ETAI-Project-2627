"""SHAP explanations of the saved models: shared by the explain command, the client and the dashboard.

What is explained: the `model` step of a saved pipeline, on the features it actually sees (after the
preprocessing and the feature selection), named after the original columns. Categorical columns are
target-encoded, so every model input still corresponds to exactly one original column.

Scales (SHAP values are additive on the model's native output, so base value + sum of SHAP = output):
  - classifier: log-odds for logistic regression and the boosting models, probability for random forests;
  - regressor: log1p(spend) when it was trained on the log target (exp of a SHAP value is a
    multiplicative factor on 1 + spend), EUR otherwise.
`shap.Explainer` is used for every model, so the final model can change without touching this code.
"""
import os
from dataclasses import dataclass

os.environ.setdefault("TQDM_DISABLE", "1")     # no progress bars from shap (client, dashboard)

import numpy as np
import pandas as pd
import shap
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder

from src.data import build_X, classification_xy, load_training_data, regression_xy

from src.features import CYCLES

PROBABILITY, LOG_ODDS, LOG_SPEND, EUR = "probability", "log-odds", "log1p(spend)", "EUR"
_SHAP_NATIVE = (LogisticRegression, LinearRegression, Ridge, RandomForestClassifier, RandomForestRegressor,
                ExtraTreesClassifier, ExtraTreesRegressor)


# --------------------------------------------------------------------------------------------------
# Features and scales
# --------------------------------------------------------------------------------------------------

def transformed_feature_metadata(pipeline) -> tuple:
    """Model-input names and the original columns they display values from."""
    prep = pipeline.named_steps["prep"]
    transformed = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

    source_by_name = {}
    categorical = prep.named_transformers_.get("categorical")
    if isinstance(categorical, object) and hasattr(categorical, "named_steps"):
        encoder = categorical.named_steps.get("encode")
        if isinstance(encoder, OneHotEncoder):
            cat_features = getattr(prep, "transformers_", ())
            cat_columns = next((columns for name, _, columns in cat_features if name == "categorical"), ())
            cat_columns = list(cat_columns)
            for i, feature in enumerate(cat_columns):
                level_names = encoder.get_feature_names_out([feature])
                for level_name in level_names:
                    source_by_name[str(level_name)] = feature

    sources = [source_by_name.get(name, name) for name in transformed]
    if "select" in pipeline.named_steps:
        keep = pipeline.named_steps["select"].get_support()
        if len(keep) != len(transformed):
            raise ValueError(
                f"Feature selection support has {len(keep)} entries, but preprocessing produced "
                f"{len(transformed)} transformed features."
            )
        transformed = [name for name, selected in zip(transformed, keep) if selected]
        sources = [source for source, selected in zip(sources, keep) if selected]
    return transformed, sources


def feature_names(pipeline) -> list:
    """Names of the transformed model inputs the model step actually sees (after selection)."""
    return transformed_feature_metadata(pipeline)[0]


def validate_transformed_features(pipeline, X: pd.DataFrame, Z: np.ndarray) -> tuple:
    """Validate preprocessing, selection, names and estimator dimensions against one matrix."""
    prep = pipeline.named_steps["prep"]
    preprocessed = np.asarray(prep.transform(X), dtype=float)
    names, sources = transformed_feature_metadata(pipeline)

    if preprocessed.shape[1] != len(prep.get_feature_names_out()):
        raise ValueError(
            f"Preprocessing produced {preprocessed.shape[1]} columns but returned "
            f"{len(prep.get_feature_names_out())} feature names."
        )
    if Z.ndim != 2:
        raise ValueError(f"Transformed model inputs must be a 2-D matrix; got shape {Z.shape}.")
    if Z.shape[1] != len(names):
        raise ValueError(
            f"Transformed model input count mismatch: matrix has {Z.shape[1]} columns, "
            f"but {len(names)} selected feature names were recovered."
        )

    model = pipeline.named_steps["model"]
    expected = getattr(model, "n_features_in_", Z.shape[1])
    if expected != Z.shape[1]:
        raise ValueError(
            f"Estimator feature count mismatch: model expects {expected} inputs, "
            f"but preprocessing and selection produced {Z.shape[1]}."
        )
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate transformed feature names are not supported: {names}")
    if len(sources) != len(names):
        raise ValueError(
            f"Feature source mapping mismatch: {len(sources)} sources for {len(names)} transformed features."
        )
    return names, sources


def transform(pipeline, X: pd.DataFrame) -> np.ndarray:
    """The model inputs: preprocessing, then feature selection (everything before the model step)."""
    Z = pipeline.named_steps["prep"].transform(X)
    if "select" in pipeline.named_steps:
        Z = pipeline.named_steps["select"].transform(Z)
    Z = np.asarray(Z, dtype=float)
    validate_transformed_features(pipeline, X, Z)
    return Z


def positive_class_index(model) -> int:
    """Locate the class labeled 1 for a binary classifier."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ValueError(
            f"Binary classification requires model.classes_; {type(model).__name__} does not provide it."
        )
    classes = np.asarray(classes)
    if classes.ndim != 1 or len(classes) != 2:
        raise ValueError(
            f"Multiclass classification is unsupported by SHAP explanations: "
            f"{type(model).__name__}.classes_={classes.tolist()}."
        )
    matches = np.flatnonzero(classes == 1)
    if len(matches) != 1:
        raise ValueError(
            f"Binary classification requires a positive class labeled 1; "
            f"{type(model).__name__}.classes_={classes.tolist()}."
        )
    return int(matches[0])


def output_scale(bundle: dict) -> str:
    """The scale SHAP values are on for this saved model."""
    model = bundle["pipeline"].named_steps["model"]
    if bundle["task"] == "regression":
        return LOG_SPEND if bundle.get("log_target") else EUR
    positive_class_index(model)
    return PROBABILITY if isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)) else LOG_ODDS


def model_output(model, Z: np.ndarray, scale: str, pipeline=None) -> np.ndarray:
    """The model's native output on `scale`: what base value + sum of SHAP values adds up to."""
    if scale == PROBABILITY:
        positive = positive_class_index(model)
        return model.predict_proba(Z)[:, positive]
    if scale == LOG_ODDS:
        positive = positive_class_index(model)
        if positive != 1:
            # Reversed binary labels: probability is the only stable representation of class 1.
            probability = model.predict_proba(Z)[:, positive]
            return logit(np.clip(probability, 1e-9, 1 - 1e-9))
        if hasattr(model, "decision_function"):
            return np.asarray(model.decision_function(Z), dtype=float)
        if hasattr(model, "get_booster"):                                     # XGBoost
            return np.asarray(model.predict(Z, output_margin=True), dtype=float)
        if hasattr(model, "booster_"):                                        # LightGBM
            return np.asarray(model.predict(Z, raw_score=True), dtype=float)
        return logit(np.clip(model.predict_proba(Z)[:, positive], 1e-9, 1 - 1e-9))
    prediction = np.asarray(model.predict(Z), dtype=float)
    if scale == LOG_SPEND and pipeline is not None and getattr(pipeline, "smear", False):
        factor = getattr(pipeline, "smear_factor_", None)
        if factor is None:
            raise ValueError(
                "A smearing regression pipeline is missing fitted smear_factor_; "
                "refit or retrain the saved pipeline before explaining it."
            )
        prediction = np.log1p(np.expm1(prediction) * float(factor))
    return prediction


def to_probability(value, scale: str):
    """Probability of a classifier output on its scale."""
    return 1 / (1 + np.exp(-np.asarray(value, dtype=float))) if scale == LOG_ODDS else value


def threshold_on_scale(threshold: float, scale: str) -> float:
    """The decision threshold (a probability) on the scale of the SHAP values."""
    return float(logit(threshold)) if scale == LOG_ODDS else float(threshold)


def format_value(value) -> str:
    """A raw feature value for display."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return "missing"
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = float(value)
        return f"{value:,.0f}" if abs(value - round(value)) < 1e-9 and abs(value) < 1e12 else (
            f"{value:,.2f}" if abs(value) >= 100 else f"{value:.4g}")
    return str(value)


def reconstruction_diagnostics(base: np.ndarray, values: np.ndarray, output: np.ndarray, scale: str) -> dict:
    """Compare base + sum(SHAP) with the exact native/pipeline output being explained."""
    reconstructed = np.asarray(base, dtype=float) + np.asarray(values, dtype=float).sum(axis=1)
    expected = np.asarray(output, dtype=float)
    if reconstructed.shape != expected.shape:
        raise ValueError(
            f"SHAP reconstruction shape mismatch: reconstructed {reconstructed.shape}, "
            f"model output {expected.shape}."
        )
    if not np.all(np.isfinite(reconstructed)) or not np.all(np.isfinite(expected)):
        raise ValueError("SHAP reconstruction or model output contains non-finite values.")

    tolerance = {
        PROBABILITY: 1e-2,
        LOG_ODDS: 1e-4,
        LOG_SPEND: 1e-6,
        EUR: 1e-6,
    }[scale]
    absolute_error = np.abs(reconstructed - expected)
    mean_error = float(absolute_error.mean())
    max_error = float(absolute_error.max())
    return {
        "scale": scale,
        "tolerance": tolerance,
        "mean_absolute_error": mean_error,
        "max_absolute_error": max_error,
        "passed": bool(max_error <= tolerance),
    }


# --------------------------------------------------------------------------------------------------
# The explainer
# --------------------------------------------------------------------------------------------------

@dataclass
class Explained:
    """SHAP result for a set of rows (positive class for the classifier)."""
    names: list            # model input names (original columns)
    values: np.ndarray     # (rows, features) SHAP values on `scale`
    base: np.ndarray       # (rows,) base value (expected output over the background)
    output: np.ndarray     # (rows,) model output on `scale`
    Z: np.ndarray          # (rows, features) model inputs (preprocessed)
    raw: pd.DataFrame      # (rows, features) the original values of those columns
    scale: str
    model_names: list = None          # the unmerged model inputs (a sin / cos pair is two inputs) ...
    model_values: np.ndarray = None   # ... their SHAP values ...
    model_Z: np.ndarray = None        # ... and values: what LIME and the coefficient table index into
    source_names: list = None         # original column for each displayed/model input
    reconstruction: dict = None       # persisted additivity diagnostics

    def shap_explanation(self, rows=None, numeric_data: bool = False) -> shap.Explanation:
        """A shap.Explanation; numeric_data=True puts raw numeric values (encoded levels for categoricals) in .data."""
        sl = slice(None) if rows is None else rows
        raw = self.raw.iloc[sl] if isinstance(sl, slice) else self.raw.iloc[[sl] if np.isscalar(sl) else sl]
        values = self.values[sl] if not np.isscalar(sl) else self.values[[sl]]
        base = self.base[sl] if not np.isscalar(sl) else self.base[[sl]]
        Z = self.Z[sl] if not np.isscalar(sl) else self.Z[[sl]]
        data = np.column_stack([pd.to_numeric(raw[c], errors="coerce") if pd.api.types.is_numeric_dtype(raw[c])
                                else Z[:, j] for j, c in enumerate(self.names)]).astype(float) if numeric_data else Z
        display = np.array([[format_value(v) for v in row] for row in raw.to_numpy(dtype=object)], dtype=object)
        return shap.Explanation(values=values, base_values=base, data=data, display_data=display,
                                feature_names=self.names)


class ModelExplainer:
    """SHAP explainer of one saved model bundle (classifier or regressor) with a background of training rows."""

    def __init__(self, bundle: dict, background: pd.DataFrame):
        self.bundle, self.pipeline = bundle, bundle["pipeline"]
        self.model = self.pipeline.named_steps["model"]
        self.names, self.source_names = transformed_feature_metadata(self.pipeline)
        self.scale = output_scale(bundle)
        background_Z = transform(self.pipeline, background)
        self.background_rows = len(background_Z)
        if bundle["task"] == "regression" and getattr(self.pipeline, "smear", False):
            if getattr(self.pipeline, "smear_factor_", None) is None:
                raise ValueError(
                    "A smearing regression pipeline is missing fitted smear_factor_; "
                    "refit or retrain the saved pipeline before explaining it."
                )
        if len(background_Z) == 0:
            raise ValueError(
                "SHAP background data is empty. Provide at least one eligible training row."
            )
        if len(background_Z) != len(background):
            raise ValueError(
                f"SHAP background row count mismatch: got {len(background_Z)} transformed rows "
                f"from {len(background)} source rows."
            )
        masker = shap.maskers.Independent(background_Z, max_samples=len(background_Z))   # use the whole background
        smeared_regression = (
            bundle["task"] == "regression"
            and getattr(self.pipeline, "smear", False)
            and getattr(self.pipeline, "smear_factor_", None) is not None
        )
        reversed_binary = (
            bundle["task"] == "classification"
            and positive_class_index(self.model) != 1
        )
        if not smeared_regression and not reversed_binary and (
            isinstance(self.model, _SHAP_NATIVE)
            or hasattr(self.model, "get_booster")
            or hasattr(self.model, "booster_")
        ):
            self.explainer = shap.Explainer(self.model, masker)
        else:     # e.g. scikit-learn's histogram boosting: explain the native output as a black box
            fn = lambda Z: model_output(self.model, Z, self.scale, self.pipeline)
            self.explainer = shap.Explainer(fn, masker)

    def explain(self, X: pd.DataFrame, check_additivity: bool = True) -> Explained:
        Z = transform(self.pipeline, X)
        try:
            result = self.explainer(Z, check_additivity=check_additivity)
        except TypeError:                       # explainers without the argument
            result = self.explainer(Z)
        values, base = np.asarray(result.values), np.asarray(result.base_values)
        if values.ndim != 2:
            if values.ndim == 3:
                positive = positive_class_index(self.model) if self.bundle["task"] == "classification" else 1
                if positive >= values.shape[2]:
                    raise ValueError(
                        f"Positive class index {positive} is outside SHAP output shape {values.shape}."
                    )
                values = values[:, :, positive]
            else:
                raise ValueError(
                    f"Unsupported SHAP values shape {values.shape}; expected (rows, features) "
                    "or (rows, features, classes)."
                )
        if values.ndim != 2 or values.shape != (len(Z), len(self.names)):
            raise ValueError(
                f"SHAP value/feature mismatch: got values shape {values.shape}, "
                f"for {len(Z)} rows and {len(self.names)} model inputs."
            )
        if np.asarray(base).ndim == 2:
            positive = positive_class_index(self.model) if self.bundle["task"] == "classification" else 1
            if positive >= np.asarray(base).shape[1]:
                raise ValueError(
                    f"Positive class index {positive} is outside SHAP base-value shape {np.asarray(base).shape}."
                )
            base = np.asarray(base)[:, positive]
        base = np.broadcast_to(base, (len(Z),)).astype(float)

        missing_sources = [source for source in self.source_names if source not in X.columns]
        if missing_sources:
            raise ValueError(
                "Cannot display raw feature values because these original columns are missing: "
                f"{sorted(set(missing_sources))}"
            )
        raw = pd.DataFrame({
            name: X[source].to_numpy()
            for name, source in zip(self.names, self.source_names)
        }).reset_index(drop=True)
        names, merged_values, merged_Z, raw = merge_cyclical(self.names, values, Z, raw)
        output = model_output(self.model, Z, self.scale, self.pipeline)
        reconstruction = reconstruction_diagnostics(base, merged_values, output, self.scale)
        if not reconstruction["passed"]:
            import warnings
            warnings.warn(
                f"SHAP reconstruction failed on {self.scale} scale: "
                f"max absolute error {reconstruction['max_absolute_error']:.6g} "
                f"exceeds tolerance {reconstruction['tolerance']:.6g}",
                RuntimeWarning,
            )
        return Explained(names, merged_values, base, output, merged_Z, raw, self.scale,
                         self.names, values, Z, self.source_names, reconstruction)


def merge_cyclical(names: list, values: np.ndarray, Z: np.ndarray, raw: pd.DataFrame) -> tuple:
    """Show a sin / cos pair (purchase_month_sin + _cos) as ONE feature (purchase_month).

    SHAP values are additive, so the two values are summed (additivity is unchanged); the shown value is the
    month (1-12) or weekday (0 = Monday) rebuilt from the pair. A pair with only one member stays as it is.
    """
    names, values, Z, raw = list(names), values.copy(), Z.copy(), raw.copy()
    for base, period in CYCLES.items():
        s, c = f"{base}_sin", f"{base}_cos"
        if s not in names or c not in names:
            continue
        js, jc = names.index(s), names.index(c)
        angle = np.arctan2(raw[s].astype(float), raw[c].astype(float)) % (2 * np.pi)
        position = np.round(angle / (2 * np.pi) * period).astype(float) % period
        shown = position + (1 if base == "purchase_month" else 0)
        shown[raw[s].isna().to_numpy()] = np.nan
        values[:, js] += values[:, jc]
        raw[s] = shown
        raw = raw.rename(columns={s: base}).drop(columns=c)
        keep = [j for j in range(len(names)) if j != jc]
        names[js] = base
        names, values, Z = [names[j] for j in keep], values[:, keep], Z[:, keep]
    return names, values, Z, raw


def background_rows(config: dict, task: str, size: int, seed: int) -> pd.DataFrame:
    """A random sample of the rows the model was trained on (the SHAP background)."""
    data, _ = load_training_data(config)
    X = (regression_xy if task == "regression" else classification_xy)(data, config)[0]
    return X.sample(n=min(size, len(X)), random_state=seed)


def build_explainers(config: dict, classifier: dict, regressor: dict) -> tuple:
    """(classifier explainer, regressor explainer), each with its own training-row background."""
    cfg = config.get("explain", {})
    size, seed = cfg.get("background_size", 200), cfg.get("seed", 42)
    return (ModelExplainer(classifier, background_rows(config, "classification", size, seed)),
            ModelExplainer(regressor, background_rows(config, "regression", size, seed)))


def scoring_X(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Model-ready columns for new purchases (the same steps as the predictions)."""
    from src.predict import model_inputs
    return model_inputs(raw, config)[1]


# --------------------------------------------------------------------------------------------------
# Groups and drivers
# --------------------------------------------------------------------------------------------------

def group_map(names: list, groups: dict) -> dict:
    """{feature: group}; a feature in no group goes to 'other'."""
    owner = {feature: group for group, members in groups.items() for feature in members}
    return {n: owner.get(n, "other") for n in names}


def group_values(ex: Explained, groups: dict) -> pd.DataFrame:
    """SHAP values summed per group (rows x groups): correlated features share their credit inside a group."""
    owner = group_map(ex.names, groups)
    frame = pd.DataFrame(ex.values, columns=ex.names)
    return frame.T.groupby(owner).sum().T


def direction_label(ex: Explained, feature: str, task: str) -> str:
    """How the SHAP value moves with the feature value (Spearman), as words."""
    if feature in CYCLES:
        return "cyclical (depends on the time of the year / week, see the dependence plot)"
    j = ex.names.index(feature)
    column = ex.raw[feature]
    numeric = pd.api.types.is_numeric_dtype(column)
    x = pd.to_numeric(column, errors="coerce").to_numpy() if numeric else ex.Z[:, j]
    ok = ~np.isnan(x)
    if ok.sum() < 10 or np.nanstd(x) == 0 or np.std(ex.values[ok, j]) == 0:
        return "no clear direction"
    rho = spearmanr(x[ok], ex.values[ok, j]).statistic
    up, down = ("higher spend", "lower spend") if task == "regression" else ("more likely to return", "less likely to return")
    what = "higher values" if numeric else "levels with a higher average outcome"
    if abs(rho) < 0.2:
        return "mixed (non-monotonic)"
    return f"{what} -> {up if rho > 0 else down}"


def driver_table(ex: Explained, task: str) -> pd.DataFrame:
    """Per feature: mean |SHAP|, mean SHAP, direction. Sorted by mean |SHAP|."""
    table = pd.DataFrame({"feature": ex.names, "mean_abs_shap": np.abs(ex.values).mean(0),
                          "mean_shap": ex.values.mean(0)})
    table["direction"] = [direction_label(ex, f, task) for f in table.feature]
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# Words for one case (client, dashboard, reports)
# --------------------------------------------------------------------------------------------------

def reasons(ex: Explained, i: int, n: int = 3) -> list:
    """The n largest contributions of row i: feature, value, SHAP value, factor (regression)."""
    order = np.argsort(-np.abs(ex.values[i]))[:n]
    return [{"feature": ex.names[j], "value": format_value(ex.raw.iloc[i, j]), "shap": float(ex.values[i, j]),
             "factor": float(np.exp(ex.values[i, j])) if ex.scale == LOG_SPEND else None} for j in order]


def reason_text(r: dict, scale: str, task: str) -> str:
    """One reason as a sentence fragment: 'prior_purchase_count = 122 raises the probability by 8.1 points'."""
    up = r["shap"] > 0
    if task == "regression":
        if scale == LOG_SPEND:
            return f"{r['feature']} = {r['value']}: " \
            f"contributes a factor of {r['factor']:.2f} on the 1 + spend scale"
        return f"{r['feature']} = {r['value']}: {r['shap']:+,.0f} EUR"
    if scale == PROBABILITY:
        return f"{r['feature']} = {r['value']}: {'raises' if up else 'lowers'} the probability by {abs(r['shap']) * 100:.1f} points"
    return f"{r['feature']} = {r['value']}: {'raises' if up else 'lowers'} the log-odds by {abs(r['shap']):.2f} (odds x{np.exp(r['shap']):.2f})"


def sentence(ex: Explained, i: int, task: str, n: int = 2) -> str:
    """One sentence on the strongest reasons for row i."""
    parts = reasons(ex, i, n)
    verb = (lambda r: "pushes towards returning" if r["shap"] > 0 else "pushes against returning") if task != "regression" \
        else (lambda r: "pushes the predicted spend higher" if r["shap"] > 0 else "pushes the predicted spend lower")
    return "; ".join(f"{r['feature']} ({r['value']}) {verb(r)}" for r in parts) + "."