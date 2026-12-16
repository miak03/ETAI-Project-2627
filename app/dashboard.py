
"""Customer-focused Commercial Intelligence Dashboard.

Run with: python main.py dashboard   (or: streamlit run app/dashboard.py)
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` imports

from src.config import load_config
from src.calibration import calibrated_threshold, format_probability_pair
from src.history import describe, first_time_buyers, load_history_table, purchase_from_row, select_purchases, settings as history_settings
from src.explain import ModelExplainer, background_rows, format_value, scoring_X, sentence, to_probability
from src.explain import reason_text, reasons
from src.predict import calibrated_probability, load_models, model_inputs, predict_purchases, spend_if_returning, spend_output
from src.conformal import conformal_interval
from src.drift import alarm_list, drift_table
from src.incentive import LIKELY, LOW, VALUABLE, add_incentive_segments, segment_summary


st.set_page_config(
    page_title="Commercial Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #14283f;
        --muted: #536579;
        --line: #dce5ed;
        --surface: #ffffff;
        --canvas: #fffafa;
        --teal: #167d78;
        --amber: #c17a16;
        --blue: #547a9f;
        --slate: #68798b;
        --rose: #b75a68;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    [data-testid="stHeader"] { background: rgba(244, 247, 251, 0.94); }
    .main .block-container {
        max-width: 1540px;
        padding: 2rem 2.25rem 3.5rem;
    }
    [data-testid="stSidebar"] {
        background: #edf2f7;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.02em; }
    h1 { font-size: 2.1rem; line-height: 1.2; margin-bottom: 0.25rem; }
    h2 { font-size: 1.4rem; line-height: 1.3; margin-top: 1.65rem; }
    h3 { font-size: 1.1rem; line-height: 1.35; }
    [data-testid="stCaptionContainer"] {
        color: var(--muted);
        font-size: 0.875rem;
        line-height: 1.5;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(20, 40, 63, 0.045);
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: var(--muted);
        border-bottom-color: var(--line);
        font-weight: 600;
        padding: 0.75rem 1rem;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--teal);
        border-bottom-color: var(--teal);
    }
    [data-testid="stTabs"] [role="tabpanel"] { padding-top: 1.25rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface);
        border-color: var(--line);
        border-radius: 12px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 10px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.75);
        border: 1px solid var(--line);
        border-radius: 10px;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px dashed #9aabba;
        border-radius: 10px;
    }
    input:focus-visible, button:focus-visible {
        outline: 3px solid rgba(22, 125, 120, 0.4);
        outline-offset: 2px;
    }
    div[data-testid="stAlert"] { border-radius: 10px; }
    @media (max-width: 768px) {
        .main .block-container { padding: 1.25rem 0.85rem 2rem; }
        h1 { font-size: 1.8rem; }
        [data-testid="stMetric"] { padding: 0.8rem; }
        [data-testid="stTabs"] button[role="tab"] { padding: 0.6rem 0.65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Commercial Intelligence")
st.caption("Customer retention and predicted value, based on the latest uploaded purchase for each customer.")


@st.cache_resource(show_spinner="Preparing the explanations ...")
def get_explainers(config_path: str):
    """SHAP explainers of the saved models, built once per session (needs the training data for the background)."""
    cfg = load_config(config_path)
    classifier, regressor = load_models(cfg)
    size, seed = cfg["explain"]["background_size"], cfg["explain"]["seed"]
    return (ModelExplainer(classifier, background_rows(cfg, "classification", size, seed)),
            ModelExplainer(regressor, background_rows(cfg, "regression", size, seed)))


@st.cache_resource(show_spinner="Loading the purchase history ...")
def get_history(config_path: str):
    """Every purchase on file (train + test, cleaned, features only) and the first-time buyers of the training data."""
    cfg = load_config(config_path)
    return load_history_table(cfg), first_time_buyers(cfg), history_settings(cfg)


def show_history_panel(purchase_table, row_index, cfg):
    """Past purchases of the customer of one uploaded purchase, from all purchases on file (src/history.py, same as the client)."""
    config_path = os.environ.get("ETAI_CONFIG", "config.yaml")
    try:
        table, firsts, settings_ = get_history(config_path)
        cleaned = model_inputs(purchase_table.loc[[row_index]], cfg)[0].iloc[0]
        desc = describe(table, firsts, purchase_from_row(cleaned, cfg), settings_)
    except Exception as e:
        st.info(f"The purchase history is not available ({e}).")
        return
    if desc["kind"] == "recorded_only":
        st.info(f"No earlier purchase of this customer is in our files, but the customer record counts {desc['recorded_prior']} earlier purchases.")
        return
    if desc["kind"] == "new":
        st.info("First purchase, no history.")
        if desc.get("high_volume"):
            p, s = desc["purchase"], desc["similar"]
            st.warning(
                f"High-volume first purchase (amount in the top {(1 - desc['quantile']) * 100:.0f}% of first purchases, "
                f">= €{desc['threshold_amount']:,.2f})."
            )
            st.write(f"**This purchase:** {p['date']:%Y-%m-%d} · gross €{p['gross']:,.2f} · discount "
                     f"{'missing' if pd.isna(p['discount']) else f'€{p['discount']:,.2f}'} · payment {p['payment_type']} · region {p['region']}")
            spend = "n/a" if s["median_spend"] is None else f"€{s['median_spend']:,.2f}"
            fallback = "" if not s["fell_back"] else f" (fallback: fewer than {s['min_group']} customers in the more specific groups)"
            st.write(f"**Similar first-time buyers in the training data:** {s['group']}, {s['size']} customers{fallback}. "
                     f"**{s['returned_pct']:.1f}%** returned within 90 days; median spend of those who returned: **{spend}**.")
            try:
                classifier_explainer, _ = get_explainers(config_path)
                ex = classifier_explainer.explain(scoring_X(purchase_table.loc[[row_index]], cfg))
                st.markdown("**Why the model says what it says (top reasons):**")
                for r in reasons(ex, 0, 3):
                    st.markdown(f"- {reason_text(r, ex.scale, 'classification')}")
            except Exception as e:
                st.info(f"The reasons are not available ({e}).")
        return

    s = desc["summary"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Purchases on file", f"{s['purchases']:,}", help=(f"The customer record counts {desc['recorded_prior']} earlier purchases."
                                                                 if desc["recorded_prior"] is not None else None))
    col2.metric("Total gross amount", f"€{s['total_gross']:,.2f}")
    col3.metric("Average gap", "n/a" if s["mean_gap_days"] is None else f"{s['mean_gap_days']:.1f} days")
    col4.metric("First / last purchase", f"{s['first']:%Y-%m-%d}", f"last {s['last']:%Y-%m-%d}", delta_color="off")
    history = desc["history"]
    reference = desc["purchase"]["date"] if pd.notna(desc["purchase"]["date"]) else s["last"]
    choice = st.radio("Show purchases from:", ["Last year", "Last 3 years", "All", "Custom range"], index=2, horizontal=True,
                      key=f"history_range_{desc['purchase']['customer_id']}")
    start = end = None
    if choice == "Last year":
        start = reference - pd.DateOffset(years=1)
    elif choice == "Last 3 years":
        start = reference - pd.DateOffset(years=3)
    elif choice == "Custom range":
        picked = st.date_input("Date range", value=(s["first"].date(), s["last"].date()), min_value=s["first"].date(),
                               max_value=max(s["last"], reference).date(), key=f"history_dates_{desc['purchase']['customer_id']}")
        if len(picked) == 2:
            start, end = picked
    shown = select_purchases(history, start=start, end=end)
    st.caption(f"{len(shown)} of {s['purchases']} purchases on file before this purchase ({reference:%Y-%m-%d}); amounts are gross, discount = global + line discount.")
    if shown.empty:
        st.info("No purchase in this period.")
    else:
        view = shown.assign(date=shown["date"].dt.strftime("%Y-%m-%d"))[["date", "gross", "discount", "payment_type", "region"]]
        st.dataframe(view.rename(columns={"date": "Date", "gross": "Gross amount", "discount": "Discount", "payment_type": "Payment type",
                                          "region": "Region"}).iloc[::-1], width="stretch", hide_index=True)


def show_why_panel(purchase_table, row_index, cfg):
    """Top 5 SHAP contributions to the return score for one purchase."""
    try:
        classifier_explainer, _ = get_explainers(os.environ.get("ETAI_CONFIG", "config.yaml"))
        ex = classifier_explainer.explain(scoring_X(purchase_table.loc[[row_index]], cfg))
    except Exception as e:
        st.info(f"The explanation is not available ({e}).")
        return
    top = sorted(range(len(ex.names)), key=lambda j: -abs(ex.values[0, j]))[:5]
    labels = [
        f"{display_feature_name(ex.names[j])}: {display_feature_value(ex.names[j], ex.raw.iloc[0, j])}"
        for j in top
    ][::-1]
    values = [ex.values[0, j] for j in top][::-1]
    unit = "probability points" if ex.scale == "probability" else f"{ex.scale}"
    scale = 100 if ex.scale == "probability" else 1
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    ax.barh(labels, [v * scale for v in values], color=["#167d78" if v > 0 else "#b75a68" for v in values])
    ax.axvline(0, color="#aab8c5", lw=0.9)
    ax.set_xlabel(f"Contribution to model score ({unit}); right = higher return score", color="#536579")
    ax.tick_params(colors="#536579", labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dce5ed")
    ax.grid(axis="x", color="#e5ebf1", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("Feature contributions describe the model output; they are not causal effects.")
    average = float(to_probability(ex.base[0], ex.scale))
    classifier = classifier_explainer.bundle
    raw_p = float(to_probability(ex.output[0], ex.scale))
    p, t = format_probability_pair(float(calibrated_probability(classifier, raw_p)), calibrated_threshold(classifier))
    verdict = "predicted return" if raw_p >= classifier["threshold"] else "predicted non-return"
    at = " (right at the threshold: at or above counts as returning)" if p == t else ""
    st.write(f"Estimated return probability: {p} (threshold {t}) -> model classification: {verdict}{at}. "
             "The bars explain the raw model score "
             f"({raw_p:.1%} against the raw threshold {classifier['threshold']:.1%}; the average purchase scores {average:.1%}), "
             "which makes the decision. " + sentence(ex, 0, "classification"))


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

FEATURE_LABELS = {
    "Total Bruto": "Gross purchase amount (€)",
    "Total Liquido": "Net purchase amount (€)",
    "Total a Pagar": "Total paid for this purchase (€)",
    "Total Imp_": "Purchase tax (€)",
    "Total Portes": "Shipping charge (€)",
    "Total Desc_ Global": "Global discount (€)",
    "Total Desc_ Linha": "Line discount (€)",
    "Custo": "Purchase cost (€)",
    "N_ Detalhes": "Number of line items",
    "invoice_count_current_purchase": "Invoices in current purchase",
    "days_since_previous_purchase": "Days since previous purchase",
    "prior_purchase_count": "Previous purchase count",
    "prior_total_spend": "Total spend before this purchase (€)",
    "prior_mean_purchase_value": "Average previous purchase (€)",
    "prior_max_purchase_value": "Largest previous purchase (€)",
    "prior_mean_gap_days": "Average days between purchases",
    "prior_std_gap_days": "Variation in purchase gaps",
    "spend_30d": "Spend in previous 30 days (€)",
    "purchase_count_30d": "Purchases in previous 30 days",
    "spend_90d": "Spend in previous 90 days (€)",
    "purchase_count_90d": "Purchases in previous 90 days",
    "spend_180d": "Spend in previous 6 months (€)",
    "purchase_count_180d": "Purchases in previous 6 months",
    "spend_365d": "Spend in previous 12 months (€)",
    "purchase_count_365d": "Purchases in previous 12 months",
    "customer_since_year": "Customer since",
    "purchase_dayofweek": "Purchase day of week",
    "purchase_month": "Purchase month",
    "purchase_dayofweek_sin": "Purchase weekday timing",
    "purchase_dayofweek_cos": "Purchase weekday timing",
    "purchase_month_sin": "Purchase month timing",
    "purchase_month_cos": "Purchase month timing",
    "tax_rate": "Tax as share of net purchase",
    "cost_ratio": "Purchase cost relative to gross amount",
    "avg_item_value": "Average value per line item (€)",
    "purchase_frequency": "Purchase frequency",
    "recency_ratio": "Time since last purchase relative to tenure",
    "recent_activity_ratio": "Recent purchase activity",
    "gap_regularity": "Regularity of purchase timing",
    "avg_recent_order_value": "Average recent purchase (€)",
    "spend_momentum": "Recent spend trend",
    "discount_rate": "Discount as share of gross amount",
    "shipping_rate": "Shipping as share of purchase amount",
    "new_customer": "First recorded purchase",
    "commercial_region": "Commercial region",
    "island": "Island",
    "payment_type": "Payment type",
    "salesperson": "Salesperson",
    "commercial_zone": "Commercial zone",
    "transport_method": "Transport method",
    "warehouse": "Warehouse",
    "document_series": "Document series",
}


def display_feature_name(feature):
    """Translate model feature identifiers into concise business-facing labels."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    for source_name in sorted(FEATURE_LABELS, key=len, reverse=True):
        if feature.startswith(f"{source_name}_"):
            return FEATURE_LABELS[source_name]
    return feature.replace("_", " ").strip().capitalize()


def display_feature_value(feature, value):
    """Keep calendar years readable while retaining standard number formatting elsewhere."""
    if feature.endswith("_year"):
        numeric_value = pd.to_numeric(value, errors="coerce")
        if pd.notna(numeric_value) and float(numeric_value).is_integer():
            return str(int(numeric_value))
    return format_value(value)


SEGMENT_ORDER = [LIKELY, VALUABLE, LOW]
SEGMENT_COLORS = {
    LIKELY: "#80bba1",
    VALUABLE: "#ef832a",
    LOW: "#5a708b",
}


def add_outcome_labels(df):
    """Label each scored row with the classifier's binary decision."""
    out = df.copy()
    returns = out["repeat_purchase_90d"].astype(bool)
    out["predicted_outcome"] = returns.map(
        {True: "Predicted to return", False: "Predicted not to return"}
    )
    return out


def plot_segment_counts(ax, values, title, xlabel):
    """Draw the three action segments with consistent colors."""
    ax.set_facecolor("#ffffff")
    counts = values.reindex(SEGMENT_ORDER, fill_value=0)
    colors = [SEGMENT_COLORS[name] for name in SEGMENT_ORDER]
    bars = ax.barh(SEGMENT_ORDER[::-1], counts.to_numpy()[::-1], color=colors[::-1], height=0.62)
    ax.set_title(title, loc="left", color="#14283f", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color="#536579")
    ax.set_xlim(left=0, right=max(1, int(counts.max()) * 1.18))
    ax.tick_params(axis="both", colors="#536579", labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dce5ed")
    ax.grid(axis="x", color="#e5ebf1", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.bar_label(bars, padding=4, color="#14283f", fontsize=9)


def show_drift_health(classifier, purchase, config):
    """Show whether uploaded features differ from the model's training reference."""
    reference = classifier.get("drift_reference")
    if not reference:
        st.info("This saved classifier has no drift reference. Retrain it to enable this check.")
        return

    try:
        drift = drift_table(reference, model_inputs(purchase, config)[1], alarm_list(config))
    except Exception as e:
        st.error(f"The data drift check could not be calculated: {e}")
        return

    behaviour = drift[drift["alarm"]]
    history = drift[~drift["alarm"]]
    counts = behaviour["status"].value_counts()
    large = int(counts.get("large", 0))
    moderate = int(counts.get("moderate", 0))
    stable = int(counts.get("ok", 0))
    col1, col2, col3 = st.columns(3)
    col1.metric("Large shifts", f"{large:,}")
    col2.metric("Moderate shifts", f"{moderate:,}")
    col3.metric("Stable behaviour features", f"{stable:,} / {len(behaviour):,}")

    columns = {"feature": "Feature", "psi": "PSI", "status": "Shift", "type": "Type"}
    changed = behaviour[behaviour["status"] != "ok"]
    if changed.empty:
        st.success("No behaviour feature has a moderate or large shift.")
    else:
        st.dataframe(changed.drop(columns="alarm").rename(columns=columns), width="stretch", hide_index=True)
        if large:
            st.warning("Large behaviour drift detected. Review the inputs before relying on these predictions.")
    if len(history):
        st.caption(
            f"History/calendar features ({len(history)}) are shown separately because they naturally grow over time "
            "and do not determine the drift alarm."
        )
        with st.expander("Show history and calendar feature shifts"):
            st.dataframe(history.drop(columns="alarm").rename(columns=columns), width="stretch", hide_index=True)

    training_rate = reference.get("base_rate")
    training_prediction = reference.get("predicted_share")
    training_summary = []
    if training_rate is not None:
        training_summary.append(f"training return rate {training_rate:.1%}")
    if training_prediction is not None:
        training_summary.append(f"training predicted-return share {training_prediction:.1%}")
    baseline = "; ".join(training_summary) if training_summary else "no training rate was saved"
    st.caption(
        f"PSI compares uploaded feature distributions with training deciles "
        f"(0.10 = moderate, 0.25 = large); {baseline}."
    )


# Upload, validate and score the file
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload a CSV of purchase rows", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to score customers and explore retention opportunities.")
    st.stop()

try:
    purchase = pd.read_csv(uploaded)
    config = load_config(os.environ.get("ETAI_CONFIG", "config.yaml"))
    reference_data = pd.read_csv("data/Project_data/test.csv")
except Exception as e:
    st.error(f"Could not load the uploaded data or configuration: {e}")
    st.stop()

data_config = config["data"]
id_column = data_config["id_column"]
customer_column = data_config["customer_column"]
date_column = data_config["date_column"]
expected_columns = list(reference_data.columns)
if purchase.empty:
    st.error("The uploaded CSV is empty.")
    st.stop()
missing = set(expected_columns) - set(purchase.columns)
unexpected = set(purchase.columns) - set(expected_columns)
if missing:
    st.warning("Missing model columns will be treated as missing values: " + ", ".join(sorted(missing)))
if unexpected:
    st.caption("Extra columns will be ignored: " + ", ".join(sorted(unexpected)))
if not {id_column, customer_column, date_column}.issubset(expected_columns):
    st.error("The reference dataset is missing columns required for customer analysis.")
    st.stop()
purchase = purchase.reindex(columns=expected_columns).copy().reset_index(drop=True)
missing_values = purchase.isna().sum()
missing_values = missing_values[missing_values > 0]
#if not missing_values.empty:
#    with st.expander(f"Data quality: {int(missing_values.sum()):,} missing values across {len(missing_values)} columns"):
#        st.dataframe(missing_values.rename("Missing values").to_frame(), width="stretch")
#        st.caption("The fitted preprocessing handles missing feature values where configured.")

try:
    classifier, regressor = load_models(config)
    predictions = predict_purchases(purchase, config, classifier, regressor).reset_index(drop=True)
    predictions = predictions.rename(columns={
        "probability": "return_probability",
        config["regression"]["target"]: "spend_if_returning",
    })
    predictions["expected_spend_next_90d"] = predictions["spend_if_returning"]
    predictions["spend_if_returning"] = spend_if_returning(purchase, config, regressor)
    predictions["spend_model_output"] = spend_output(purchase, config, regressor)
    spend_low, spend_high = conformal_interval(regressor, predictions["spend_model_output"].to_numpy())
    if spend_low is not None:
        predictions["spend_lower"], predictions["spend_upper"] = spend_low, spend_high
    predictions["calibrated_probability"] = calibrated_probability(classifier, predictions["return_probability"])
    predictions["calibrated_threshold"] = calibrated_threshold(classifier)
    predictions["value_weighted_spend"] = predictions["calibrated_probability"] * predictions["spend_if_returning"]
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()
if len(predictions) != len(purchase):
    st.error("The number of predictions does not match the number of uploaded purchase rows.")
    st.stop()

metadata = purchase[[id_column, customer_column, date_column]].copy()
prediction_values = predictions.drop(columns=[id_column, customer_column, date_column], errors="ignore")
purchase_results = pd.concat([metadata, prediction_values], axis=1)
purchase_results[date_column] = pd.to_datetime(purchase_results[date_column], errors="coerce")
required_prediction_columns = [
    "return_probability", "repeat_purchase_90d", "spend_if_returning",
    "expected_spend_next_90d", "value_weighted_spend",
]
missing_predictions = [column for column in required_prediction_columns if column not in purchase_results]
if missing_predictions:
    st.error("Prediction output is missing required columns: " + ", ".join(missing_predictions))
    st.stop()

identified = purchase_results[purchase_results[customer_column].notna()].copy()
customer_results = (
    identified.sort_values(date_column, kind="stable", na_position="first")
    .drop_duplicates(subset=[customer_column], keep="last")
    .copy()
)
purchase_counts = identified.groupby(customer_column).size()
customer_results["purchase_count_in_upload"] = customer_results[customer_column].map(purchase_counts)
purchase_results = add_outcome_labels(purchase_results)
customer_results = add_outcome_labels(customer_results)
purchase_results = add_incentive_segments(purchase_results)
customer_results = add_incentive_segments(customer_results)
total_customers = int(customer_results[customer_column].nunique())
missing_customer_ids = int(purchase_results[customer_column].isna().sum())
overview_tab, ranked_tab, explorer_tab, health_tab = st.tabs(
    ["Segment overview", "Ranked list for action", "Customer explorer", "Model health"]
)

with overview_tab:
    st.subheader("Customer segments")
    if customer_results.empty:
        st.info("No identified customers are available in this upload.")
    else:
        returns = customer_results["repeat_purchase_90d"].astype(bool)
        return_count = int(returns.sum())
        not_return_count = int((~returns).sum())
        return_share = float(returns.mean())
        expected_spend = float(customer_results["expected_spend_next_90d"].sum())
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Unique customers", f"{total_customers:,}")
        col2.metric(
            "Predicted to return",
            f"{return_count:,}",
            f"{return_share:.1%} of customers",
            delta_color="off",
            delta_arrow="off",
        )
        col3.metric(
            "Below return threshold",
            f"{not_return_count:,}",
            f"{1 - return_share:.1%} of customers",
            delta_color="off",
            delta_arrow="off",
        )
        col4.metric("Predicted expected spend", f"€{expected_spend:,.0f}")
        st.caption(
            "One row per customer, using the latest uploaded purchase. Expected spend is a model estimate for that "
            "purchase's next 90 days, not a guaranteed sale or a campaign forecast."
        )

        customer_counts = customer_results["segment"].value_counts().reindex(SEGMENT_ORDER, fill_value=0)
        purchase_segment_counts = purchase_results["segment"].value_counts().reindex(SEGMENT_ORDER, fill_value=0)
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            plot_segment_counts(ax, customer_counts, "Customer segments", "Unique customers")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(7, 3.5))
            plot_segment_counts(ax, purchase_segment_counts, "Purchase-level segments", "Scored purchases")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        definitions = [
            (LIKELY, "Return probability is at or above the model's saved decision threshold."),
            (VALUABLE, "Below the return threshold, with predicted spend at or above the upload's median."),
            (LOW, "Below the return threshold, with predicted spend below the upload's median."),
        ]
        st.subheader("How the groups are defined")
        definition_keys = {LIKELY: "likely", VALUABLE: "valuable", LOW: "low"}
        definition_styles = "\n".join(
            f'.st-key-group-definition-{definition_keys[name]} [data-testid="stVerticalBlockBorderWrapper"], '
            f'.st-key-group-definition-{definition_keys[name]} '
            f'{{ border-color: {SEGMENT_COLORS[name]} !important; }}'
            for name, _ in definitions
        )
        st.markdown(f"<style>{definition_styles}</style>", unsafe_allow_html=True)
        for name, rule in definitions:
            with st.container(border=True, key=f"group-definition-{definition_keys[name]}"):
                st.markdown(f"**{name}**")
                st.write(rule)
        st.caption(
            "The classifier predicts return / non-return. The two at-risk groups are a separate rule-based split by "
            "median predicted spend—not clustering. The median is calculated from this upload, so the split can change "
            "with a different file."
        )
        with st.expander("Why include purchase-level context?"):
            st.write(
                f"The file contains {len(purchase_results):,} scored purchase rows for {total_customers:,} identified "
                "customers. Customer counts are the planning view; purchase counts show individual scored occasions. "
                "Repeated customers appear more than once in the purchase chart."
            )
            st.caption(
                "Do not interpret the sum of purchase-level 90-day forecasts as unique customer revenue: forecasts "
                "from multiple purchases for one person can have overlapping time windows."
            )

with ranked_tab:
    st.header("Ranked list for action")
    if customer_results.empty:
        st.info("No identified customers are available to rank.")
    else:
        incentive = add_incentive_segments(customer_results)
        incentive_summary = segment_summary(incentive)
        st.write(
            "Who to look at first: unlike the **Segment overview**, which summarizes counts in three groups, this list orders customers "
            "by **value at risk** (the chance that the customer does *not* return, times what they would spend if they did). "
            "Each customer is counted once, using their latest uploaded purchase."
        )
        st.write(
            "Business hypothesis for review: customers high on the list may be worth contacting; the model does not estimate "
            "the effect of an intervention."
        )
        for column, (_, segment) in zip(st.columns(3), incentive_summary.iterrows()):
            column.metric(
                segment["segment"],
                f"{int(segment['customers']):,} customers ({segment['share']:.0%})",
                f"value at risk €{segment['total_value_at_risk']:,.0f}",
                delta_color="off",
                delta_arrow="off",
            )
        st.caption(
            "Likely to return = calibrated probability at or above the calibrated decision threshold. "
            "At risk and valuable = below the threshold and predicted spend (if returning) in the top half of this upload. "
            "At risk, low value = below the threshold and in the lower half."
        )
        choice = st.selectbox("Show segment:", ["All", *incentive_summary["segment"]], index=0)
        shown_incentive = incentive if choice == "All" else incentive[incentive["segment"] == choice]
        incentive_table = shown_incentive.sort_values("value_at_risk", ascending=False)[
            [
                customer_column,
                "calibrated_probability",
                "calibrated_threshold",
                "spend_if_returning",
                "value_at_risk",
                "segment",
            ]
        ].rename(
            columns={
                customer_column: "Customer ID",
                "calibrated_probability": "Probability of returning",
                "calibrated_threshold": "Decision threshold",
                "spend_if_returning": "Spend if returning (€)",
                "value_at_risk": "Value at risk (€)",
                "segment": "Segment",
            }
        )
        st.dataframe(incentive_table, width="stretch", hide_index=True)
        st.caption(
            "Probability of returning is calibrated. The decision threshold is the calibrated equivalent of the model's saved threshold. "
            "Value at risk = (1 − probability) × predicted spend if returning. Segment is a review grouping, not a clustering result."
        )
        to_contact = incentive[incentive["segment"] == VALUABLE].sort_values("value_at_risk", ascending=False)
        contact_columns = [
            customer_column,
            "calibrated_probability",
            "calibrated_threshold",
            "spend_if_returning",
            "value_at_risk",
        ] + [column for column in ("spend_lower", "spend_upper") if column in to_contact.columns]
        st.download_button(
            f"Download the 'At risk and valuable' list ({len(to_contact):,} customers)",
            to_contact[contact_columns].to_csv(index=False).encode("utf-8"),
            file_name="at_risk_and_valuable_customers.csv",
            mime="text/csv",
            disabled=to_contact.empty,
        )

with explorer_tab:
    st.subheader("Find a customer")
    spend_options = [column for column in ("Total Liquido", "Total a Pagar") if column in purchase]
    if not spend_options:
        st.warning("No recognised purchase-value column was found in the upload.")
    else:
        spend_column = st.selectbox("Purchase amount field", spend_options)
        history_data = purchase[[customer_column, date_column, spend_column]].copy()
        history_data[date_column] = pd.to_datetime(history_data[date_column], errors="coerce")
        history_data[spend_column] = pd.to_numeric(history_data[spend_column], errors="coerce")
        history_data = history_data.dropna(subset=[customer_column])
        customer_history = history_data.groupby(customer_column).agg(
            total_purchases=(spend_column, "count"), total_historical_spend=(spend_column, "sum"),
            average_purchase_value=(spend_column, "mean"), first_purchase=(date_column, "min"), last_purchase=(date_column, "max"),
        ).reset_index()
        if customer_history.empty:
            st.info("No customer purchase history is available.")
        else:
            search_id = st.text_input("Search by customer ID", placeholder="Enter a customer ID")
            if search_id.strip():
                matching = history_data[history_data[customer_column].astype(str).str.strip() == search_id.strip()]
                if matching.empty:
                    st.warning("No customer with that ID was found in this upload.")
                else:
                    selected_id = matching[customer_column].iloc[0]
                    customer_purchases = matching.sort_values(date_column, kind="stable")
                    customer_stats = customer_history[customer_history[customer_column] == selected_id].iloc[0]
                    st.markdown(f"### Customer {selected_id}")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Purchases in upload", f"{int(customer_stats['total_purchases']):,}")
                    col2.metric("Historical spend in upload", f"€{customer_stats['total_historical_spend']:,.2f}")
                    col3.metric("Average purchase value", f"€{customer_stats['average_purchase_value']:,.2f}")
                    latest = customer_results[customer_results[customer_column] == selected_id]
                    if not latest.empty:
                        latest = latest.iloc[-1]
                        probability, threshold = format_probability_pair(latest["calibrated_probability"], latest["calibrated_threshold"])
                        st.subheader("Latest customer prediction")
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Calibrated return probability", probability)
                        col1.caption(f"Decision threshold: {threshold}")
                        col2.metric("Spend if returning", f"€{latest['spend_if_returning']:,.2f}")
                        col3.metric("Expected spend", f"€{latest['expected_spend_next_90d']:,.2f}")
                        st.caption("This is the prediction for the customer's latest uploaded purchase.")
                        row_index = latest.name
                        st.subheader("What influenced the model score?")
                        show_why_panel(purchase, row_index, config)
                        with st.expander("Purchase history before this scored purchase"):
                            show_history_panel(purchase, row_index, config)
                    else:
                        st.info("The customer has purchase history in the upload but no scored customer record.")
                    st.subheader("Purchase history in this upload")
                    chart_data = customer_purchases.dropna(subset=[date_column, spend_column]).sort_values(date_column).set_index(date_column)[[spend_column]]
                    if chart_data.empty:
                        st.info("No dated purchase amounts are available to chart.")
                    else:
                        st.line_chart(chart_data, y=spend_column, color="#167d78")
                    purchase_table = customer_purchases[[date_column, spend_column]].sort_values(date_column, ascending=False, na_position="last")
                    purchase_table = purchase_table.rename(columns={date_column: "Purchase date", spend_column: "Purchase value (€)"})
                    st.dataframe(purchase_table, width="stretch", hide_index=True)
            else:
                st.info("Enter a customer ID to see the latest prediction and purchase history.")

            with st.expander("Top customers and detailed prediction tables"):
                ranking_choice = st.selectbox("Rank customers by", [
                    "Value-weighted predicted spend", "Total historical spend", "Number of purchases", "Average purchase value",
                ])
                if ranking_choice == "Value-weighted predicted spend":
                    top = customer_results.sort_values("value_weighted_spend", ascending=False).head(10)[[
                        customer_column, "calibrated_probability", "spend_if_returning", "value_weighted_spend", "predicted_outcome",
                    ]].rename(columns={
                        customer_column: "Customer ID", "calibrated_probability": "Return probability",
                        "spend_if_returning": "Spend if returning (€)", "value_weighted_spend": "Value-weighted spend (€)",
                        "predicted_outcome": "Predicted outcome",
                    })
                else:
                    rank_column = {
                        "Total historical spend": "total_historical_spend", "Number of purchases": "total_purchases",
                        "Average purchase value": "average_purchase_value",
                    }[ranking_choice]
                    top = customer_history.sort_values(rank_column, ascending=False).head(10).rename(columns={
                        customer_column: "Customer ID", "total_purchases": "Purchases",
                        "total_historical_spend": "Historical spend (€)", "average_purchase_value": "Average purchase (€)",
                    })
                st.dataframe(top, width="stretch", hide_index=True)
                level = st.radio("Detailed predictions", ["Customers", "Purchases"], horizontal=True)
                detail = customer_results if level == "Customers" else purchase_results
                st.caption("Customers uses the latest uploaded purchase per person; Purchases can include the same customer more than once.")
                sort_options = ["expected_spend_next_90d", "return_probability", "spend_if_returning", "value_weighted_spend"]
                sort_by = st.selectbox("Sort detailed rows by", sort_options)
                detail = detail.sort_values(sort_by, ascending=False)
                visible_columns = [
                    id_column, customer_column, date_column, "return_probability", "calibrated_probability",
                    "repeat_purchase_90d", "spend_if_returning", "expected_spend_next_90d", "value_weighted_spend", "predicted_outcome",
                ]
                visible_columns = [column for column in visible_columns if column in detail]
                st.dataframe(detail[visible_columns], width="stretch", hide_index=True)
                st.download_button(
                    "Download detailed predictions", detail[visible_columns].to_csv(index=False).encode("utf-8"),
                    file_name="customer_predictions.csv" if level == "Customers" else "purchase_predictions.csv", mime="text/csv",
                )
        if missing_customer_ids:
            st.caption(f"{missing_customer_ids:,} purchase rows without a customer ID are excluded from customer analysis.")

with health_tab:
    st.subheader("Model and data health")
    st.write(
        "This checks saved model metadata and whether uploaded features differ from training data. "
        "Prediction accuracy cannot be measured here because the uploaded file has no known future outcomes."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Classifier", str(classifier.get("model", "Saved classifier")))
    col2.metric("Regressor", str(regressor.get("model", "Saved regressor")))
    col3.metric("Decision threshold", f"{float(classifier['threshold']):.1%}")
    versions = classifier.get("versions", {})
    st.caption(
        f"Saved versions: scikit-learn {versions.get('scikit-learn', 'not recorded')} · "
        f"Python {versions.get('python', 'not recorded')}."
    )
    st.subheader("Uploaded data quality")
    col1, col2 = st.columns(2)
    col1.metric("Purchase rows", f"{len(purchase):,}")
    col2.metric("Rows without customer ID", f"{missing_customer_ids:,}")
    if missing_customer_ids:
        st.info("Rows without a customer ID are scored as purchases but excluded from customer-level views.")
    if not missing_values.empty:
        st.dataframe(missing_values.rename("Missing values").to_frame(), width="stretch")
    st.subheader("Feature drift")
    show_drift_health(classifier, purchase, config)