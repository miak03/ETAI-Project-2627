"""The explain command's work: global and local SHAP plots, cross-checks (permutation importance, coefficients,
LIME) and the summary tables written to reports/explain/summary.md."""
import re
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score

from src.data import load_data
from src.explain import LOG_ODDS, LOG_SPEND, PROBABILITY, Explained, ModelExplainer, background_rows, driver_table, format_value, group_map, group_values, reason_text, reasons, scoring_X, threshold_on_scale, to_probability, positive_class_index, model_output
from src.experiment import setup_classification, setup_regression

KEY_COLUMNS = ["prior_purchase_count", "purchase_count_365d", "spend_365d", "prior_total_spend",
               "days_since_previous_purchase", "customer_tenure_days", "Total Bruto"]
UNIT = {PROBABILITY: "probability (a SHAP value of 0.05 = 5 percentage points)",
        LOG_ODDS: "log-odds (exp = odds multiplier)",
        LOG_SPEND: "log1p(spend) (exp = factor on 1 + spend)", "EUR": "EUR"}
LIME_SEEDS = (0, 1, 2)     # the stability check
LIME_TRUST = 0.3           # below this fidelity (R2) a LIME explanation is not to be trusted
PERSON_CASES = ("loyal", "new", "retention")     # side-by-side images: a high, a low and a near-threshold probability


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path.name


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# --------------------------------------------------------------------------------------------------
# Global plots
# --------------------------------------------------------------------------------------------------

def global_plots(ex: Explained, tag: str, out: Path, n_top: int, groups: dict, task: str) -> dict:
    """Bar, beeswarm, three dependence plots, and the grouped bar / beeswarm. Returns {plot kind: file name}."""
    files, unit = {}, UNIT[ex.scale]
    expl = ex.shap_explanation(numeric_data=True)
    title = f"{tag}: {{}}\nSHAP on the {ex.scale} scale"

    shap.plots.bar(expl, max_display=n_top, show=False)
    plt.gca().set_xlabel(f"mean |SHAP| ({unit})")
    plt.gcf().suptitle(title.format("average impact of each feature"), y=1.02)
    files["bar"] = _save(plt.gcf(), out / f"{tag}_global_bar.png")

    shap.plots.beeswarm(expl, max_display=n_top, show=False)
    plt.gcf().suptitle(title.format("every test purchase (colour = feature value)"), y=1.02)
    files["beeswarm"] = _save(plt.gcf(), out / f"{tag}_global_beeswarm.png")

    for rank, name in enumerate(driver_table(ex, task).feature[:3], start=1):
        files[f"dependence_{rank}"] = _save(dependence_figure(ex, expl, name, tag), out / f"{tag}_dependence_{rank}_{_slug(name)}.png")

    grouped = group_values(ex, groups)
    gexpl = shap.Explanation(values=grouped.to_numpy(), base_values=ex.base, feature_names=list(grouped.columns))
    shap.plots.bar(gexpl, max_display=len(grouped.columns), show=False)
    plt.gca().set_xlabel(f"mean |sum of the SHAP values of the group| ({unit})")
    plt.gcf().suptitle(title.format("grouped features"), y=1.02)
    files["group_bar"] = _save(plt.gcf(), out / f"{tag}_group_bar.png")
    shap.plots.beeswarm(gexpl, max_display=len(grouped.columns), show=False)
    plt.gcf().suptitle(title.format("grouped features, every test purchase"), y=1.02)
    files["group_beeswarm"] = _save(plt.gcf(), out / f"{tag}_group_beeswarm.png")
    return files


def dependence_figure(ex: Explained, expl, name: str, tag: str):
    """SHAP value against the feature value, coloured by the feature it interacts with most.

    (Drawn with matplotlib: shap's own scatter plot garbles the colour-bar ticks with this matplotlib version.)
    """
    j = ex.names.index(name)
    inter = shap.utils.approximate_interactions(name, expl.values, expl.data, feature_names=ex.names)
    other = ex.names[inter[0]]
    x, c, y = expl.data[:, j], expl.data[:, ex.names.index(other)], expl.values[:, j]
    lo, hi = np.nanpercentile(c, [1, 99])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    points = ax.scatter(x, y, c=c, cmap="coolwarm", vmin=lo, vmax=hi if hi > lo else lo + 1, s=9, alpha=0.8)
    fig.colorbar(points, ax=ax, label=f"{other} (colour clipped at the 1st-99th percentile)")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    categorical = not pd.api.types.is_numeric_dtype(ex.raw[name])
    ax.set_xlabel(name + (" (target-encoded level)" if categorical else ""))
    ax.set_ylabel(f"SHAP value ({ex.scale})")
    ax.set_title(f"{tag}: dependence on {name}")
    fig.tight_layout()
    return fig


def group_correlation(X: pd.DataFrame, groups: dict, out: Path) -> tuple:
    """Spearman evidence for the grouping: within-group vs between-group correlation, strongest pairs, heatmap."""
    owner = group_map(list(X.columns), groups)
    cols = [c for g in groups for c in groups[g] if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    corr = X[cols].corr(method="spearman")
    rows = []
    for g, members in groups.items():
        inside = [m for m in members if m in cols]
        if len(inside) < 2:
            continue
        sub = corr.loc[inside, inside].to_numpy()
        within = np.nanmean(np.abs(sub[np.triu_indices(len(inside), 1)]))
        outside = [c for c in cols if owner[c] != g]
        between = np.nanmean(np.abs(corr.loc[inside, outside].to_numpy()))
        rows.append({"group": g, "features": len(inside), "mean |rho| inside": within, "mean |rho| with other groups": between})
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().rename("rho").reset_index()
    pairs.columns = ["a", "b", "rho"]
    strong = pairs[pairs.rho.abs() >= 0.8].assign(same_group=lambda t: t.a.map(owner) == t.b.map(owner))
    strong = strong.reindex(strong.rho.abs().sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(cols)), cols, fontsize=6)
    edge = np.cumsum([sum(m in cols for m in groups[g]) for g in groups])[:-1] - 0.5
    for e in edge:
        ax.axhline(e, color="k", lw=0.6)
        ax.axvline(e, color="k", lw=0.6)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
    ax.set_title("Correlation of the features, ordered by group (black lines separate the groups)")
    return pd.DataFrame(rows), strong, _save(fig, out / "group_correlation.png")


# --------------------------------------------------------------------------------------------------
# Local plots
# --------------------------------------------------------------------------------------------------

def waterfall(ex: Explained, i: int, title: str, path: Path, threshold: float | None = None, extra: str = "") -> str:
    """Waterfall of row i. States the scale, the result (probability / EUR) and marks the decision threshold."""
    expl = ex.shap_explanation(i, numeric_data=False)[0]
    shap.plots.waterfall(expl, max_display=12, show=False)
    fig = plt.gcf()
    ax = fig.axes[0]
    out = float(ex.output[i])
    if ex.scale in (PROBABILITY, LOG_ODDS):
        result = f"P(return) = {float(to_probability(out, ex.scale)):.1%}"
    elif ex.scale == LOG_SPEND:
        result = f"predicted spend = {np.expm1(out):,.0f} EUR"
    else:
        result = f"predicted spend = {out:,.0f} EUR"
    if threshold is not None:
        t = threshold_on_scale(threshold, ex.scale)
        ax.axvline(t, color="crimson", ls="--", lw=1.2)
        lo, hi = ax.get_xlim()
        pad = 0.04 * (hi - lo)
        ax.set_xlim(min(lo, t - pad), max(hi, t + pad))
        ax.text(t, ax.get_ylim()[1], f" threshold {threshold:.2f}", color="crimson", va="bottom", ha="left", fontsize=8)
    note = " (bars: exp(value) = factor on 1 + spend)" if ex.scale == LOG_SPEND else ""
    fig.suptitle(f"{title}\nscale: {ex.scale}{note}; {result}{extra}", y=1.06, fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------------

def select_test_cases(X: pd.DataFrame, raw: pd.DataFrame, prob: np.ndarray, spend_all: np.ndarray, threshold: float) -> list:
    """The classifier cases from the unseen test purchases: (key, title, row index(es), why)."""
    decision = prob >= threshold
    count = X["prior_purchase_count"].fillna(0).to_numpy()
    taken, cases = set(), []

    def pick(mask, score, key, title, why, largest=True):
        idx = np.flatnonzero(mask & ~np.isin(np.arange(len(X)), list(taken)))
        if not len(idx):
            return
        best = idx[np.argmax(score[idx])] if largest else idx[np.argmin(score[idx])]
        taken.add(best)
        cases.append({"key": key, "title": title, "rows": [int(best)], "why": why})

    n = len(X)
    pick(decision & (prob >= 0.8), count, "loyal", "Loyal frequent buyer",
         "most earlier purchases among the predicted returners with probability >= 0.80")
    occasional = (count >= 1) & (count <= 5) & (X["purchase_count_365d"].fillna(0).to_numpy() <= 2)
    median_occ = np.median(prob[occasional]) if occasional.any() else 0.5
    pick(occasional, -np.abs(prob - median_occ), "occasional", "Occasional customer",
         f"1-5 earlier purchases and at most 2 in the last year; the one closest to the median probability ({median_occ:.2f}) of that group")
    new = count == 0
    median_new = np.median(prob[new]) if new.any() else 0.5
    pick(new, -np.abs(prob - median_new), "new", "Brand-new customer (no earlier purchase)",
         f"prior_purchase_count = 0; the one closest to the median probability ({median_new:.2f}) of the new customers")
    pick(np.ones(n, bool), -np.abs(prob - threshold), "borderline", "Borderline case",
         f"probability closest to the decision threshold ({threshold:.2f})")
    non = ~decision
    if non.any():
        median_non = np.median(prob[non])
        pick(non & (prob >= median_non),
            prob * spend_all,
            "retention",
            "Retention opportunity",
            f"predicted NOT to return but probability >= the median of the predicted non-returners ({median_non:.2f}) "
            "(the dashboard's definition); the one with the largest probability x spend-if-returning")
        pick(non,
            spend_all,
            "high_spender_no_return",
            "High spender predicted NOT to return",
            "highest predicted spend-if-returning among the predicted non-returners")

    # the same customer, two purchases, probability changed the most
    frame = pd.DataFrame({"customer": X["customer_id"].to_numpy(), "prob": prob, "date": pd.to_datetime(raw["purchase_date"]).to_numpy()})
    spread = frame.groupby("customer").prob.agg(lambda s: s.max() - s.min())
    spread = spread[frame.groupby("customer").size() >= 2]
    if len(spread):
        cust = spread.idxmax()
        part = frame[frame.customer == cust]
        a, b = part.prob.idxmin(), part.prob.idxmax()
        first, second = sorted([a, b], key=lambda r: frame.date[r])
        cases.append({"key": "same_customer", "title": f"Customer {int(cust)}: two purchases", "rows": [int(first), int(second)],
                      "why": f"the customer whose predicted probability differs most between two test purchases "
                             f"({prob[a]:.2f} to {prob[b]:.2f}); explained at both purchases (earlier, then later)"})
    return cases


def case_values(X: pd.DataFrame, i: int, extra: dict) -> str:
    cells = [f"{c} = {format_value(X[c].iloc[i])}" for c in KEY_COLUMNS if c in X]
    return "; ".join(cells + [f"{k} = {v}" for k, v in extra.items()])


def refit_on_training_part(bundle: dict, ctx: dict, regression: bool) -> dict:
    """The tuned pipeline refit on the training part only (hold-out untouched): honest errors."""
    y = np.log1p(ctx["y_train"]) if regression and bundle.get("log_target") else ctx["y_train"]
    pipeline = clone(bundle["pipeline"]).fit(ctx["X_train"], y)
    return {**bundle, "pipeline": pipeline}


# --------------------------------------------------------------------------------------------------
# Cross-checks
# --------------------------------------------------------------------------------------------------

def permutation_table(bundle: dict, ctx: dict, explainer: ModelExplainer, ex: Explained, task: str, repeats: int, seed: int):
    """Permutation importance on the hold-out vs mean |SHAP| of the same (refit) model on the same rows."""
    regression = task == "regression"
    X, y = ctx["X_holdout"], ctx["y_holdout"]
    pipeline = explainer.pipeline
    if regression:
        log = bundle.get("log_target")
        score = lambda est, X_, y_: -float(np.sqrt(np.mean(((np.expm1(est.predict(X_)) if log else est.predict(X_)) - y_) ** 2)))
    else:
        thr = bundle["threshold"]
        score = {"f1": lambda est, X_, y_: f1_score(y_, (est.predict_proba(X_)[:, 1] >= thr).astype(int)),
                 "roc_auc": lambda est, X_, y_: roc_auc_score(y_, est.predict_proba(X_)[:, 1])}
    result = permutation_importance(pipeline, X, y, scoring=score if not regression else {"rmse": score}, n_repeats=repeats,
                                    random_state=seed, n_jobs=1)     # columns permuted one at a time on the raw table
    cols = list(X.columns)
    main = result["rmse" if regression else "f1"]
    perm = pd.Series(main.importances_mean, index=cols)
    shap_abs = pd.Series(np.abs(ex.model_values).mean(0), index=ex.model_names)     # per model input (sin and cos apart)
    table = pd.DataFrame({"mean_abs_shap": shap_abs, "perm_importance": perm.reindex(shap_abs.index),
                          "perm_std": pd.Series(main.importances_std, index=cols).reindex(shap_abs.index)})
    if not regression:     # threshold-free companion: F1 at one fixed threshold is a noisy score to shuffle
        table["perm_auc"] = pd.Series(result["roc_auc"].importances_mean, index=cols).reindex(shap_abs.index)
        table["perm_auc_std"] = pd.Series(result["roc_auc"].importances_std, index=cols).reindex(shap_abs.index)
    table["shap_rank"] = table.mean_abs_shap.rank(ascending=False).astype(int)
    table["perm_rank"] = table.perm_importance.rank(ascending=False, method="min").astype(int)
    table["rank_gap"] = table.perm_rank - table.shap_rank
    rho = spearmanr(table.mean_abs_shap, table.perm_importance).statistic
    if "perm_auc" in table:
        table["perm_auc_rank"] = table.perm_auc.rank(ascending=False, method="min").astype(int)
        rho = (float(rho), float(spearmanr(table.mean_abs_shap, table.perm_auc).statistic))
    return table.sort_values("mean_abs_shap", ascending=False), rho


def rankings_figure(table: pd.DataFrame, task: str, scale: str, n_top: int, path: Path) -> str:
    """Mean |SHAP| next to permutation importance (mean +- std), the features in the same order (by mean |SHAP|) in every panel."""
    top = table.head(n_top).iloc[::-1]                     # table is sorted by mean |SHAP|; the largest ends up on top
    panels = [("mean_abs_shap", None, f"mean |SHAP| ({scale})")]
    if task == "regression":
        panels.append(("perm_importance", "perm_std", "permutation: rise in RMSE (EUR)"))
    else:
        panels += [("perm_importance", "perm_std", "permutation: F1 lost"), ("perm_auc", "perm_auc_std", "permutation: ROC-AUC lost")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 0.34 * len(top) + 1.8), sharey=True)
    y = np.arange(len(top))
    for ax, (column, std, label) in zip(axes, panels):
        ax.barh(y, top[column], xerr=None if std is None else top[std], color="#4C72B0" if std is None else "#DD8452", capsize=2)
        ax.axvline(0, color="grey", lw=0.6)
        ax.set_title(label, fontsize=10)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0].set_yticks(y, top.index, fontsize=8)
    fig.suptitle(f"{'Classifier' if task == 'classification' else 'Regressor'}: two rankings of the same features "
                 "(pipeline refit on the training part, hold-out rows; bars of permutation: mean ± std)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def person_figure(ex: Explained, i: int, lime: dict, names: list, title: str, path: Path, n_shap: int = 8) -> str:
    """One customer: SHAP contributions (with the customer's values) next to LIME's weights, same features on the same line."""
    shap_order = [ex.model_names[j] for j in np.argsort(-np.abs(ex.model_values[i]))[:n_shap]]
    weights = {names[j]: w for j, w in lime["top"]}
    features = shap_order + [f for f in weights if f not in shap_order]

    def label(name):
        shown = name if name in ex.names else re.sub(r"_(sin|cos)$", "", name)     # a sin / cos input shows its month / weekday
        return f"{name} = {format_value(ex.raw.iloc[i, ex.names.index(shown)])}"

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.42 * len(features) + 2), sharey=True)
    y = np.arange(len(features))[::-1]
    contributions = [ex.model_values[i, ex.model_names.index(f)] for f in features]
    colour = lambda v: "#C44E52" if v > 0 else "#4C72B0"
    left.barh(y, contributions, color=[colour(v) for v in contributions])
    right.barh(y, [weights.get(f, 0.0) for f in features], color=[colour(weights.get(f, 0.0)) for f in features])
    for position, f in zip(y, features):
        if f not in weights:
            right.text(0, position, " not in LIME's top 5", va="center", fontsize=7, color="grey")
    left.set_yticks(y, [label(f) for f in features], fontsize=8)
    for ax in (left, right):
        ax.axvline(0, color="grey", lw=0.6)
    base = float(ex.base[i])
    left.set_title(f"SHAP contributions ({ex.scale})\nbase value {base:.2f} (= {float(to_probability(base, ex.scale)):.1%})", fontsize=10)
    verdict = "usable" if lime["fidelity"] >= LIME_TRUST else f"below {LIME_TRUST}: do not trust"
    right.set_title(f"LIME weights (probability)\nfidelity R2 = {lime['fidelity']:.2f} ({verdict})", fontsize=10)
    fig.suptitle(f"{title}: P(return) = {float(to_probability(ex.output[i], ex.scale)):.1%}   (red raises it, blue lowers it)", fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def coefficient_table(explainer: ModelExplainer, ex: Explained):
    """For a linear model: coefficients (per robust-scaled unit, about one IQR of the feature) next to SHAP."""
    model = explainer.model
    coef = getattr(model, "coef_", None)
    if coef is None:
        return None
    coef = np.ravel(coef)
    if explainer.bundle["task"] == "classification" and positive_class_index(model) == 0:
        coef = -coef
    names, values, Z = ex.model_names, ex.model_values, ex.model_Z        # one row per model input (sin and cos apart)
    table = pd.DataFrame({"coef": coef, "factor_per_unit": np.exp(coef), "coef_x_std": coef * Z.std(0),
                          "mean_abs_shap": np.abs(values).mean(0)}, index=names)
    table["coef_rank"] = table.coef_x_std.abs().rank(ascending=False).astype(int)
    table["shap_rank"] = table.mean_abs_shap.rank(ascending=False).astype(int)
    table["sign_agrees"] = np.sign(table.coef) == [np.sign(spearmanr(Z[:, j], values[:, j]).statistic) if Z[:, j].std() > 0 else 0
                                                  for j in range(len(names))]
    return table.sort_values("mean_abs_shap", ascending=False)


def lime_explain(explainer: ModelExplainer, background_Z: np.ndarray, z: np.ndarray, regression: bool, samples: int, seed: int) -> dict:
    """LIME for one row in the model-input space: the top-5 (index, weight) pairs and how far to trust them.

    `fidelity` is LIME's own score (explanation.score): the weighted R2 of its local linear surrogate on the perturbed rows. `local_pred` is what that
    surrogate predicts for the row, `model_pred` what the model predicts (classifier: probability of returning; regressor: its output scale).
    A new LIME explainer is built for every row, so the result depends only on the row and the seed, not on which rows were explained before.
    """
    lime = LimeTabularExplainer(background_Z, feature_names=explainer.names, mode="regression" if regression else "classification",
                                discretize_continuous=True, random_state=seed)
    if regression:
        fn = lambda Z: model_output(explainer.model, np.asarray(Z), explainer.scale)
    else:
        positive = positive_class_index(explainer.model)
        def fn(Z):
            p1 = explainer.model.predict_proba(Z)[:, positive]
            return np.column_stack([1 - p1, p1])
    e = lime.explain_instance(z, fn, num_features=5, num_samples=samples, **({} if regression else {"labels": (1,)}))
    row = np.asarray(z)[None, :]
    # label 1: the positive class, or (regression) the prediction itself; LIME stores a sign-flipped copy under 0
    return {"top": sorted(e.local_exp[1], key=lambda t: -abs(t[1]))[:5], "fidelity": float(e.score), "local_pred": float(np.ravel(e.local_pred)[0]),
            "model_pred": float(fn(row)[0] if regression else fn(row)[0, 1])}


def lime_stability(explainer: ModelExplainer, background_Z: np.ndarray, z: np.ndarray, regression: bool, samples: int) -> dict:
    """The three largest LIME features of one row with each seed of LIME_SEEDS, and whether they stay the same."""
    top = [[explainer.names[j] for j, _ in lime_explain(explainer, background_Z, z, regression, samples, seed)["top"][:3]] for seed in LIME_SEEDS]
    return {**{f"seed {seed}": ", ".join(names) for seed, names in zip(LIME_SEEDS, top)},
            "same three features": "yes" if len({frozenset(t) for t in top}) == 1 else "no",
            "same order": "yes" if len({tuple(t) for t in top}) == 1 else "no"}


def lime_comparison(ex: Explained, rows: list, lime: list) -> list:
    """Per case: top-5 SHAP vs top-5 LIME (overlap, who disagrees)."""
    out = []
    for i, entries in zip(rows, lime):
        # LIME works on the model inputs (sin and cos apart); compare on the model inputs for both methods
        shap_top = [ex.model_names[j] for j in np.argsort(-np.abs(ex.model_values[i]))[:5]]
        lime_top_names = [ex.model_names[j] for j, _ in entries]
        lime_sign = {ex.model_names[j]: w for j, w in entries}
        agree = [f for f in shap_top if f in lime_sign and np.sign(lime_sign[f]) == np.sign(ex.model_values[i, ex.model_names.index(f)])]
        out.append({"shap": shap_top, "lime": lime_top_names, "overlap": len(set(shap_top) & set(lime_top_names)),
                    "sign_agree": len(agree), "only_shap": [f for f in shap_top if f not in lime_top_names],
                    "only_lime": [f for f in lime_top_names if f not in shap_top]})
    return out


# --------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------

def _md_table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    rows = ["| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |"
            for r in frame.itertuples(index=False)]
    return head + "\n" + "\n".join(rows)


def run(config: dict, classifier: dict, regressor: dict, out: Path) -> None:
    cfg = config["explain"]
    n_top, seed, groups = cfg["n_top"], cfg["seed"], cfg["groups"]
    out.mkdir(parents=True, exist_ok=True)
    clf_explainer, reg_explainer = (ModelExplainer(classifier, background_rows(config, "classification", cfg["background_size"], seed)),
                                    ModelExplainer(regressor, background_rows(config, "regression", cfg["background_size"], seed)))
    raw = load_data(config["data"]["test_path"])
    X = scoring_X(raw, config)
    threshold = classifier["threshold"]
    md = ["# Explainability summary (generated by `python main.py explain`)\n",
          f"Classifier: **{classifier['model']}** (threshold {threshold:.4f}), SHAP scale **{clf_explainer.scale}**. "
          f"Regressor: **{regressor['model']}**, SHAP scale **{reg_explainer.scale}**. "
          f"Global plots use the {len(X)} purchases of test.csv; the background is {cfg['background_size']} random training rows.\n",
          "\n**Model distinction:** test.csv and saved-model explanations use the final deployment pipelines, "
          "refit on the deployment training population (including holdout IDs). Holdout-error explanations "
          "use separate pipelines refit only on the eligible training part, so their performance is out-of-sample.\n"]

    diagnostics = {"classifier": {}, "regressor": {}}     # additivity checks: written to reports/explain/, never into the saved models
    print("Explaining test.csv with both models ...", flush=True)
    clf_ex, reg_ex = clf_explainer.explain(X), reg_explainer.explain(X)
    prob = to_probability(clf_ex.output, clf_ex.scale).astype(float)
    spend_all = np.expm1(reg_ex.output) if reg_ex.scale == LOG_SPEND else reg_ex.output
    for name, ex in (("classifier", clf_ex), ("regressor", reg_ex)):
        md.append(
            f"- Additivity check ({name}, final deployment model): "
            f"mean |base + sum(SHAP) - model output| = {ex.reconstruction['mean_absolute_error']:.2g}; "
            f"max = {ex.reconstruction['max_absolute_error']:.2g} "
            f"on the {ex.scale} scale (tolerance {ex.reconstruction['tolerance']:.2g})."
        )

    diagnostics["classifier"]["deployment"] = {
        "task": "classification",
        "population": "test.csv",
        "model_role": "final deployment pipeline",
        "background_rows": clf_explainer.background_rows,
        "background_seed": seed,
        **clf_ex.reconstruction,
    }
    diagnostics["regressor"]["deployment"] = {
        "task": "regression",
        "population": "test.csv",
        "model_role": "final deployment pipeline",
        "background_rows": reg_explainer.background_rows,
        "background_seed": seed,
        **reg_ex.reconstruction,
    }

    # ---- global
    print("Global plots ...", flush=True)
    corr_table, strong, heatmap = group_correlation(X, groups, out)
    md += ["\n## Grouping evidence\n", "Features of a group are strongly correlated, so inside a group the credit is shared "
           "between them: read single-feature differences inside a group as *in our model the effect is carried by ...*, "
           "not as *X matters more than Y*.\n", _md_table(corr_table, "{:.2f}"),
           f"\nStrongest pairs (|Spearman rho| >= 0.8), {len(strong)} in total, {int(strong.same_group.sum())} inside one group:\n",
           _md_table(strong.head(15), "{:.2f}"), f"\n![correlation]({heatmap})\n"]
    drivers = {}
    np.random.seed(seed)          # shap's beeswarm jitters the dots with numpy's global generator: the same picture on every run
    for task, tag, ex in (("classification", "classifier", clf_ex), ("regression", "regressor", reg_ex)):
        files = global_plots(ex, tag, out, n_top, groups, task)
        table = driver_table(ex, task)
        drivers[tag] = table
        grouped = group_values(ex, groups)
        gtable = pd.DataFrame({"group": grouped.columns, "mean_abs_group_shap": np.abs(grouped).mean().to_numpy(),
                               "mean_group_shap": grouped.mean().to_numpy()}).sort_values("mean_abs_group_shap", ascending=False)
        md += [f"\n## Global: {tag} ({ex.scale})\n", "Top features (mean |SHAP|, direction):\n",
               _md_table(table.head(n_top)), "\nGrouped (SHAP values of a group summed per purchase):\n", _md_table(gtable)]
        md += [f"\n![{k}]({v})" for k, v in files.items()]

    # ---- local, classifier (test.csv)
    print("Local cases ...", flush=True)
    cases = select_test_cases(X, raw, prob, spend_all, threshold)
    clf_cases = []
    md += ["\n## Local explanations: classifier, unseen test purchases\n"]
    for case in cases:
        for pos, i in enumerate(case["rows"]):
            suffix = "" if len(case["rows"]) == 1 else f" ({'earlier' if pos == 0 else 'later'} purchase)"
            name = f"clf_case_{case['key']}{'' if len(case['rows']) == 1 else '_' + str(pos + 1)}.png"
            title = f"Classifier, {case['title']}{suffix}: test row {i} (ID {raw[config['data']['id_column']].iloc[i]})"
            waterfall(clf_ex, i, title, out / name, threshold)
            clf_cases.append((i, name))
            md += [f"\n### {case['title']}{suffix}\n", f"*Why chosen:* {case['why']}.\n",
                   f"*Key values:* {case_values(X, i, {'P(return)': f'{prob[i]:.1%}', 'decision': 'returns' if prob[i] >= threshold else 'does not return', 'spend-if-returning': f'{spend_all[i]:,.0f} EUR'})}.\n",
                   "*Top reasons:* " + "; ".join(reason_text(r, clf_ex.scale, "classification") for r in reasons(clf_ex, i, 5)) + ".\n",
                   f"![{name}]({name})"]
        if len(case["rows"]) == 2:
            a, b = case["rows"]
            changed = pd.DataFrame({"feature": clf_ex.names,
                                    "earlier": [format_value(v) for v in clf_ex.raw.iloc[a]],
                                    "later": [format_value(v) for v in clf_ex.raw.iloc[b]],
                                    "shap_change": clf_ex.values[b] - clf_ex.values[a]})
            changed = changed.reindex(changed.shap_change.abs().sort_values(ascending=False).index).head(6)
            md += [f"\n*What changed between the two purchases (largest SHAP changes, on the {clf_ex.scale} scale):*\n", _md_table(changed)]

    # ---- hold-out errors with the pipeline refit on the training part
    print("Hold-out errors (refit on the training part) ...", flush=True)
    cls_ctx, reg_ctx = setup_classification(config), setup_regression(config)
    cls_refit = refit_on_training_part(classifier, cls_ctx, False)
    reg_refit = refit_on_training_part(regressor, reg_ctx, True)
    cls_bg = cls_ctx["X_train"].sample(n=min(cfg["background_size"], len(cls_ctx["X_train"])), random_state=seed)
    reg_bg = reg_ctx["X_train"].sample(n=min(cfg["background_size"], len(reg_ctx["X_train"])), random_state=seed)
    cls_refit_explainer, reg_refit_explainer = ModelExplainer(cls_refit, cls_bg), ModelExplainer(reg_refit, reg_bg)
    h_cls = cls_refit_explainer.explain(cls_ctx["X_holdout"])
    h_prob = to_probability(h_cls.output, h_cls.scale).astype(float)
    y_h = cls_ctx["y_holdout"].to_numpy()
    pred_h = h_prob >= threshold
    err_cases = []
    fp = np.flatnonzero(pred_h & (y_h == 0))
    fn_ = np.flatnonzero(~pred_h & (y_h == 1))
    if len(fp):
        err_cases.append(("hold_out_false_positive", "False positive (hold-out)", int(fp[np.argmax(h_prob[fp])]),
                          "the false positive with the highest predicted probability (the most confident wrong 'will return')"))
    if len(fn_):
        err_cases.append(("hold_out_false_negative", "False negative (hold-out)", int(fn_[np.argmin(h_prob[fn_])]),
                          "the false negative with the lowest predicted probability (the most confident wrong 'will not return')"))
    md += ["\n## Local explanations: classifier, hold-out errors (pipeline refit on the training part only)\n"]
    hold_rows = []
    for key, title, i, why in err_cases:
        name = f"clf_case_{key}.png"
        waterfall(h_cls, i, f"Classifier, {title}: actual = {y_h[i]}", out / name, threshold)
        hold_rows.append((i, name))
        md += [f"\n### {title}\n", f"*Why chosen:* {why}. Actual outcome: {'returned' if y_h[i] else 'did not return'}.\n",
               f"*Key values:* {case_values(cls_ctx['X_holdout'], i, {'P(return)': f'{h_prob[i]:.1%}'})}.\n",
               "*Top reasons:* " + "; ".join(reason_text(r, h_cls.scale, 'classification') for r in reasons(h_cls, i, 5)) + ".\n",
               f"![{name}]({name})"]

    # ---- local, regressor
    md += ["\n## Local explanations: regressor (SHAP on log1p(spend); factor on 1 + spend = exp(SHAP value))\n"]
    returners = np.flatnonzero(prob >= threshold)
    if len(returners) == 0:
        raise ValueError(
            "Cannot create regression local examples: "
            "the classifier predicts no returners in the test data."
        )
    typical = returners[np.argmin(np.abs(spend_all[returners] - np.median(spend_all[returners])))]
    high = returners[np.argmax(spend_all[returners])]
    h_reg = reg_refit_explainer.explain(reg_ctx["X_holdout"])
    h_spend = np.expm1(h_reg.output) if h_reg.scale == LOG_SPEND else h_reg.output
    diagnostics["classifier"]["holdout_evaluation"] = {
        "task": "classification",
        "population": "classification holdout",
        "model_role": "pipeline refit on eligible training rows only",
        "background_rows": cls_refit_explainer.background_rows,
        "background_seed": seed,
        **h_cls.reconstruction,
    }
    diagnostics["regressor"]["holdout_evaluation"] = {
        "task": "regression",
        "population": "regression holdout",
        "model_role": "pipeline refit on eligible training rows only",
        "background_rows": reg_refit_explainer.background_rows,
        "background_seed": seed,
        **h_reg.reconstruction,
    }
    md += [
        "\n### Holdout reconstruction diagnostics (evaluation pipelines)\n",
        f"- Classifier mean/max error: "
        f"{h_cls.reconstruction['mean_absolute_error']:.2g}/"
        f"{h_cls.reconstruction['max_absolute_error']:.2g} "
        f"on {h_cls.scale} scale.",
        f"- Regressor mean/max error: "
        f"{h_reg.reconstruction['mean_absolute_error']:.2g}/"
        f"{h_reg.reconstruction['max_absolute_error']:.2g} "
        f"on {h_reg.scale} scale.",
    ]
    actual = reg_ctx["y_holdout"].to_numpy()
    worst = int(np.argmax(np.abs(h_spend - actual)))
    reg_cases = [("high_spender", "High spender", reg_ex, int(high), f"the highest predicted spend among the predicted returners ({spend_all[high]:,.0f} EUR)", None),
                 ("typical_spender", "Typical spender", reg_ex, int(typical), f"predicted spend closest to the median of the predicted returners ({np.median(spend_all[returners]):,.0f} EUR)", None),
                 ("large_error", "Large error (hold-out)", h_reg, worst, f"the hold-out returner with the largest absolute error (actual {actual[worst]:,.0f} EUR, pipeline refit on the training part)", actual[worst])]
    reg_rows = []
    for key, title, ex, i, why, actual_value in reg_cases:
        name = f"reg_case_{key}.png"
        extra = f"; actual = {actual_value:,.0f} EUR" if actual_value is not None else ""
        waterfall(ex, i, f"Regressor, {title}", out / name, extra=extra)
        reg_rows.append((key, ex, i, name))
        source = X if ex is reg_ex else reg_ctx["X_holdout"]
        md += [f"\n### {title}\n", f"*Why chosen:* {why}.\n", f"*Key values:* {case_values(source, i, {})}.\n",
               "*Top reasons (factors on 1 + spend):* " + "; ".join(reason_text(r, ex.scale, "regression") for r in reasons(ex, i, 5)) + ".\n",
               f"![{name}]({name})"]

    # ---- cross-checks
    print("Cross-checks: permutation importance ...", flush=True)
    md += ["\n## Cross-checks\n", "### Permutation importance on the hold-out vs SHAP (both for the pipeline refit on the training part)\n",
           f"Classifier: F1 at the saved threshold; regressor: RMSE in EUR. Importance = score lost when the column is shuffled "
           f"({cfg['permutation_repeats']} repeats). Permutation importance understates correlated features (the others stand in).\n"]
    perm_summary, ranking_files = {}, {}
    for task, bundle, ctx, explainer, ex in (("classification", cls_refit, cls_ctx, cls_refit_explainer, h_cls),
                                             ("regression", reg_refit, reg_ctx, reg_refit_explainer, h_reg)):
        table, rho = permutation_table(bundle, ctx, explainer, ex, task, cfg["permutation_repeats"], seed)
        perm_summary[task] = rho
        tag = "classifier" if task == "classification" else "regressor"
        ranking_files[tag] = rankings_figure(table, task, ex.scale, n_top, out / f"rankings_{tag}.png")
        rho_text = (f"**{rho[0]:.2f}** with the F1 importance and **{rho[1]:.2f}** with the ROC-AUC importance (threshold-free companion)"
                    if isinstance(rho, tuple) else f"**{rho:.2f}**")
        far = table.reindex(table.rank_gap.abs().sort_values(ascending=False).index).head(5)
        md += [f"\n**{task}**: Spearman rank agreement between mean |SHAP| and permutation importance = {rho_text} "
               f"({len(table)} features).\n", _md_table(table.head(n_top).reset_index().rename(columns={"index": "feature"}), "{:.4f}"),
               "\nLargest rank disagreements (permutation rank - SHAP rank):\n",
               _md_table(far.reset_index().rename(columns={"index": "feature"})[["feature", "shap_rank", "perm_rank", "rank_gap", "perm_importance"]], "{:.4f}"),
               f"\n![rankings_{tag}]({ranking_files[tag]})"]

    coef = coefficient_table(reg_explainer, reg_ex)
    md += ["\n### Linear regression: coefficients vs SHAP (saved regressor)\n"]
    if coef is not None:
        md += ["Coefficients are per robust-scaled unit (about one inter-quartile range of the feature); `factor_per_unit` = exp(coef) is the "
               "multiplicative effect on 1 + spend; `coef_x_std` is the coefficient times the spread of the scaled feature.\n",
               _md_table(coef.reset_index().rename(columns={"index": "feature"}), "{:.4f}"),
               f"\nRank agreement coefficient-based vs SHAP: Spearman {spearmanr(coef.coef_x_std.abs(), coef.mean_abs_shap).statistic:.2f}; "
               f"the sign of every coefficient agrees with the direction of its SHAP values: {bool(coef.sign_agrees.all())}."]
    else:
        md += ["(not a linear model)"]
    clf_coef = coefficient_table(clf_explainer, clf_ex)
    if clf_coef is not None:
        md += ["\n### Classifier odds ratios (linear classifier)\n", _md_table(clf_coef.reset_index().rename(columns={"index": "feature"}), "{:.4f}")]

    print("Cross-checks: LIME ...", flush=True)
    md += ["\n### LIME vs SHAP on the same cases (comparison only)\n",
           "LIME fits a local linear model around the case in the space of the model inputs; top 5 features of each method. For the classifier LIME "
           "works on the **probability** scale (SHAP on log-odds), for the regressor on the scale of its output.\n",
           f"**Fidelity** is LIME's own score: the R2 of its local linear model on the perturbed rows. **Below about {LIME_TRUST} the LIME explanation "
           "should not be trusted for that case**: the straight line it fits does not describe the model there. `LIME local prediction` against "
           "`model output` is the second check: how well that line reproduces the case itself.\n"]
    trust, compare_rows, stability_rows, person_files = [], [], [], []
    jobs = [("classifier", clf_explainer, clf_ex, clf_cases, False, clf_explainer.explain(background_rows(config, "classification", 1000, seed))),
            ("classifier hold-out", cls_refit_explainer, h_cls, hold_rows, False, cls_refit_explainer.explain(cls_bg, check_additivity=False)),
            ("regressor", reg_explainer, reg_ex, [(i, n) for k, e, i, n in reg_rows if e is reg_ex], True, reg_explainer.explain(background_rows(config, "regression", 1000, seed))),
            ("regressor hold-out", reg_refit_explainer, h_reg, [(i, n) for k, e, i, n in reg_rows if e is h_reg], True, reg_refit_explainer.explain(reg_bg))]
    for label, explainer, ex, rows, is_reg, bg in jobs:
        if not rows:
            continue
        results = [lime_explain(explainer, bg.model_Z, ex.model_Z[i], is_reg, cfg["lime_samples"], seed) for i, _ in rows]
        comparisons = lime_comparison(ex, [i for i, _ in rows], [r["top"] for r in results])
        for (i, name), r, c in zip(rows, results, comparisons):
            case = {"model": label, "case": name.removesuffix(".png"), "row": i}
            trust.append({**case, "model output": r["model_pred"], "LIME local prediction": r["local_pred"], "fidelity R2": r["fidelity"],
                          f"trust (R2 >= {LIME_TRUST})": "yes" if r["fidelity"] >= LIME_TRUST else "NO"})
            compare_rows.append({**case, **c})
            stability_rows.append({**case, **lime_stability(explainer, bg.model_Z, ex.model_Z[i], is_reg, cfg["lime_samples"])})
            if label == "classifier" and case["case"].removeprefix("clf_case_") in PERSON_CASES:
                key = case["case"].removeprefix("clf_case_")
                title = next(c["title"] for c in cases if c["key"] == key)
                person_files.append(person_figure(ex, i, r, explainer.names, title, out / f"person_{key}.png"))
    if compare_rows:
        lt = pd.DataFrame(compare_rows)
        view = lt.assign(shap_top5=lt.shap.map(", ".join), lime_top5=lt.lime.map(", ".join),
                         only_in_shap=lt.only_shap.map(", ".join), only_in_lime=lt.only_lime.map(", ".join))
        tt, st = pd.DataFrame(trust), pd.DataFrame(stability_rows)
        md += ["\n**Fidelity: how far to trust each LIME explanation**\n", _md_table(tt, "{:.3f}"),
               f"\n{int((tt['fidelity R2'] >= LIME_TRUST).sum())} of {len(tt)} cases reach a fidelity of {LIME_TRUST}.",
               f"\n**Stability: top 3 LIME features with seeds {', '.join(map(str, LIME_SEEDS))}**\n", _md_table(st),
               f"\nSame three features with all seeds in {int((st['same three features'] == 'yes').sum())} of {len(st)} cases, "
               f"in the same order in {int((st['same order'] == 'yes').sum())}.",
               "\n**Agreement with SHAP**\n",
               _md_table(view[["model", "case", "row", "overlap", "sign_agree", "shap_top5", "lime_top5", "only_in_shap", "only_in_lime"]]),
               f"\nMean overlap of the top 5: {lt.overlap.mean():.1f} / 5; mean number of the SHAP top 5 found by LIME with the same sign: {lt.sign_agree.mean():.1f} / 5."]

    if person_files:
        md += ["\n### SHAP and LIME side by side for single customers\n"] + [f"![{name}]({name})" for name in person_files]

    (out / "shap_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    diagnostic_rows = []
    for bundle_name, populations in diagnostics.items():
        for population, checks in populations.items():
            diagnostic_rows.append({"bundle": bundle_name, "population": population, **checks})
    pd.DataFrame(diagnostic_rows).to_csv(out / "shap_diagnostics.csv", index=False)

    path = out / "summary.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nPlots and summary written to {out}/ (summary: {path})")
    print("permutation vs SHAP rank agreement (Spearman):", perm_summary)
