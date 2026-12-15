
"""Commercial Intelligence Dashboard.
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
from src.explain import ModelExplainer, background_rows, scoring_X, sentence, to_probability
from src.explain import reason_text, reasons
from src.predict import calibrated_probability, load_models, model_inputs, predict_purchases, spend_if_returning, spend_output
from src.conformal import conformal_interval
from src.drift import alarm_list, drift_table
from src.incentive import VALUABLE, add_incentive_segments, segment_summary


st.set_page_config(
    page_title="Commercial Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("Commercial Intelligence Dashboard")

st.write(
    "Analyze purchase-level return probabilities and predicted "
    "spending, alongside aggregated customer statistics."
)

st.info(
    "The model predicts customer behaviour; it does not estimate campaign "
    "effectiveness or causal effects. Suggested actions are hypotheses for "
    "business review, not proven interventions."
)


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
    labels = [f"{ex.names[j]} = {ex.raw.iloc[0, j]}" for j in top][::-1]
    values = [ex.values[0, j] for j in top][::-1]
    unit = "probability points" if ex.scale == "probability" else f"{ex.scale}"
    scale = 100 if ex.scale == "probability" else 1
    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.barh(labels, [v * scale for v in values], color=["#d6336c" if v > 0 else "#1c7ed6" for v in values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"contribution to the model score ({unit}); right = higher return score")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    st.pyplot(fig)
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

def add_customer_segments(df):
    """Assign commercial segments using return decision and spend."""

    df = df.copy()

    if df.empty:
        df["customer_segment"] = pd.Series(dtype="object")
        return df

    high_return = df["repeat_purchase_90d"].astype(bool)
    high_spend = pd.Series(False, index=df.index)
    returning_spend = df.loc[high_return, "spend_if_returning"].dropna()
    if not returning_spend.empty:
        above_median_spend = df["spend_if_returning"].ge(returning_spend.median()).fillna(False)
        high_spend = high_return & above_median_spend

    nonreturning = ~high_return
    retention_opportunity = pd.Series(False, index=df.index)
    nonreturning_probability = df.loc[nonreturning, "return_probability"].dropna()
    if not nonreturning_probability.empty:
        retention_opportunity = (
            nonreturning
            & df["return_probability"].ge(nonreturning_probability.median()).fillna(False)
        )

    df["customer_segment"] = "Predicted non-return / lower score"

    df.loc[
        high_return & high_spend,
        "customer_segment",
    ] = "Predicted return / higher spend"

    df.loc[retention_opportunity, "customer_segment"] = "Potential retention target"

    df.loc[
        high_return & ~high_spend,
        "customer_segment",
    ] = "Predicted return / lower spend"

    return df


def show_segmentation(df, title):
    """Display segment counts and expected-spend distribution."""

    st.subheader(title)
    st.write(
        "How the scored records split into four groups, by the return decision and the predicted spend. "
        "It describes the whole file, unlike the **Ranked list for action** below, which orders customers "
        "one by one to show who to look at first."
    )

    if df.empty:
        st.info("No records available for this analysis.")
        return

    segment_counts = (
        df["customer_segment"]
        .value_counts()
        .reindex(
            [
                "Predicted return / higher spend",
                "Potential retention target",
                "Predicted return / lower spend",
                "Predicted non-return / lower score",
            ],
            fill_value=0,
        )
    )

    left, right = st.columns(2)

    with left:
        st.write("Records by segment")
        st.bar_chart(segment_counts)

    with right:
        st.write(
            "Predicted spend distribution "
            "(zero for predicted non-returners)"
        )

        spend = df["expected_spend_next_90d"].dropna()

        if not spend.empty:
            bins = min(10, max(1, spend.nunique()))

            histogram = pd.cut(
                spend,
                bins=bins,
                include_lowest=True,
            ).value_counts().sort_index()

            histogram.index = histogram.index.astype(str)

            st.bar_chart(histogram)
        else:
            st.info("No expected-spend values available.")


def show_recommendations(df, unit_name):
    """Display model-based business hypotheses for review."""

    st.subheader("Business hypotheses for review")

    if df.empty:
        st.info("No records available for this review.")
        return

    counts = df["customer_segment"].value_counts()

    high_potential = counts.get("Predicted return / higher spend", 0)
    retention = counts.get("Potential retention target", 0)
    maintain = counts.get("Predicted return / lower spend", 0)
    low_priority = counts.get("Predicted non-return / lower score", 0)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Predicted return / higher spend**")
        st.write(
            f"{high_potential:,} {unit_name} are classified above the return "
            "threshold and have relatively high predicted spend if they return."
        )
        st.write(
            "Business hypothesis for review: assess whether loyalty or upsell "
            "outreach is appropriate; its effect is not estimated."
        )

        st.markdown("**Potential retention target**")
        st.write(
            f"{retention:,} {unit_name} are classified below the return "
            "threshold but have relatively higher predicted return probability "
            "than other predicted non-returners."
        )
        st.write(
            "Business hypothesis for review: consider testing retention "
            "outreach; the model does not estimate whether it would change behaviour."
        )

    with col2:
        st.markdown("**Predicted return / lower spend**")
        st.write(
            f"{maintain:,} {unit_name} are classified above the return "
            "threshold and have relatively lower predicted spend if they return."
        )
        st.write(
            "Business hypothesis for review: assess whether cross-sell "
            "outreach is appropriate; any effect on spend or return is unknown."
        )

        st.markdown("**Predicted non-return / lower score**")
        st.write(
            f"{low_priority:,} {unit_name} are classified below the return "
            "threshold and have relatively lower predicted return probability "
            "than the potential-retention-target group."
        )
        st.write(
            "Business review: assess whether low-cost outreach or no additional "
            "action is appropriate; no intervention effect is estimated."
        )


# --------------------------------------------------
# 1. Upload purchase data
# --------------------------------------------------

st.sidebar.header("Data")

uploaded = st.sidebar.file_uploader(
    "Upload a CSV containing multiple purchase rows",
    type=["csv"],
)

if uploaded is None:
    st.info("Upload a CSV file to generate the commercial dashboard.")
    st.stop()


# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

try:
    purchase = pd.read_csv(uploaded)
    config = load_config(os.environ.get("ETAI_CONFIG", "config.yaml"))
    reference = pd.read_csv("data/Project_data/test.csv")

except Exception as e:
    st.error("Could not load the uploaded data or configuration.")
    st.exception(e)
    st.stop()


data_config = config["data"]

id_column = data_config["id_column"]
customer_column = data_config["customer_column"]
date_column = data_config["date_column"]

expected_columns = list(reference.columns)
uploaded_columns = set(purchase.columns)

missing = set(expected_columns) - uploaded_columns
unexpected = uploaded_columns - set(expected_columns)

if purchase.empty:
    st.error("The uploaded CSV is empty.")
    st.stop()

if missing:
    st.warning(
        "Some expected columns are absent and will be treated as missing "
        "values by the prediction pipeline:"
    )
    st.write(sorted(missing))

if unexpected:
    st.warning("Unexpected columns will be ignored:")
    st.write(sorted(unexpected))

required_columns = {id_column, customer_column, date_column}

if not required_columns.issubset(expected_columns):
    st.error(
        "The reference dataset is missing one or more columns "
        "needed for customer-level analysis."
    )
    st.stop()

# Match the reference schema; absent fields become missing values.
purchase = purchase.reindex(columns=expected_columns).copy().reset_index(drop=True)

# Report missing values.
missing_values = purchase.isna().sum()
missing_values = missing_values[missing_values > 0]

if not missing_values.empty:
    st.warning(
        "Some uploaded values are missing. The fitted preprocessing "
        "pipeline handles missing feature values where configured."
    )
    st.dataframe(
        missing_values.rename("Missing values").to_frame(),
        width="stretch",
    )


# --------------------------------------------------
# 3. Generate predictions
# --------------------------------------------------

st.header("Predictions")

try:
    classifier, regressor = load_models(config)
    predictions = predict_purchases(
        purchase,
        config,
        classifier,
        regressor,
    ).reset_index(drop=True)
    predictions = predictions.rename(
        columns={
            "probability": "return_probability",
            config["regression"]["target"]: "spend_if_returning",
        }
    )
    # Expected spend keeps the official output (0 for the predicted non-returners); spend_if_returning is the
    # regressor's prediction for EVERY row, so the value of a non-returner can be ranked (value-weighted spend).
    predictions["expected_spend_next_90d"] = predictions["spend_if_returning"]
    predictions["spend_if_returning"] = spend_if_returning(purchase, config, regressor)
    # The regressor's model output (log scale) and its conformal interval for the spend of a returning customer (None for an older regressor).
    predictions["spend_model_output"] = spend_output(purchase, config, regressor)
    _low, _high = conformal_interval(regressor, predictions["spend_model_output"].to_numpy())
    if _low is not None:
        predictions["spend_lower"], predictions["spend_upper"] = _low, _high
    # The value uses the CALIBRATED probability (the decision keeps the raw one); same as the raw one if the model has no calibrator.
    predictions["calibrated_probability"] = calibrated_probability(classifier, predictions["return_probability"])
    predictions["calibrated_threshold"] = calibrated_threshold(classifier)     # the decision threshold on the calibrated scale
    predictions["value_weighted_spend"] = predictions["calibrated_probability"] * predictions["spend_if_returning"]

except Exception as e:
    st.error("Prediction failed.")
    st.exception(e)
    st.stop()


if len(predictions) != len(purchase):
    st.error(
        "The number of predictions does not match the number "
        "of uploaded purchase rows."
    )
    st.stop()


# Drift panel: how far the uploaded rows are from the training data, feature by feature (src/drift.py).
with st.expander("Data drift check (is the new data like the training data?)"):
    reference = classifier.get("drift_reference")
    if not reference:
        st.info("The saved classifier has no drift reference (retrain it to get one).")
    else:
        drift = drift_table(reference, model_inputs(purchase, config)[1], alarm_list(config))
        behaviour, history = drift[drift["alarm"]], drift[~drift["alarm"]]
        counts = behaviour["status"].value_counts()
        st.write(f"**Behaviour features** (decide the alarm): **{int(counts.get('large', 0))}** with a large shift (PSI >= 0.25), **{int(counts.get('moderate', 0))}** moderate "
                 f"(0.1 - 0.25), **{int(counts.get('ok', 0))}** stable, out of {len(behaviour)}.")
        columns = {"feature": "Feature", "psi": "PSI", "status": "Shift", "type": "Type"}
        shown = behaviour[behaviour["status"] != "ok"]
        if shown.empty:
            st.success("No behaviour feature has drifted.")
        else:
            st.dataframe(shown.drop(columns="alarm").rename(columns=columns), width="stretch", hide_index=True)
            if (behaviour["status"] == "large").any():
                st.warning("Large behaviour drift: check the model on recent data. In our walk-forward test retraining did not improve "
                           "the tuned model (reports/WALK_FORWARD.md).")
        if len(history):
            st.caption(f"History and calendar features ({len(history)}) are expected to grow over time as customers get older and are not used for the alarm: "
                       f"{int((history['status'] == 'large').sum())} large, {int((history['status'] == 'moderate').sum())} moderate.")
            with st.expander("Show them"):
                st.dataframe(history.drop(columns="alarm").rename(columns=columns), width="stretch", hide_index=True)
        returned_share = float(predictions["repeat_purchase_90d"].mean())
        st.caption(f"Predicted returners: {returned_share:.1%} of the uploaded purchases; training return rate {reference['base_rate']:.1%}"
                   + ("" if reference.get("predicted_share") is None else f", predicted share on the training part {reference['predicted_share']:.1%}")
                   + ". PSI = Population Stability Index of the feature's training deciles vs the new data (0.1 moderate, 0.25 large).")

# Attach identifiers and dates from the original upload.
metadata = purchase[
    [id_column, customer_column, date_column]
].copy()

prediction_values = predictions.drop(
    columns=[id_column, customer_column, date_column],
    errors="ignore",
)

purchase_results = pd.concat(
    [metadata, prediction_values],
    axis=1,
)

purchase_results[date_column] = pd.to_datetime(
    purchase_results[date_column],
    errors="coerce",
)

required_prediction_columns = [
    "return_probability",
    "repeat_purchase_90d",
    "spend_if_returning",
    "expected_spend_next_90d",
    "value_weighted_spend",
]

missing_predictions = [
    col for col in required_prediction_columns
    if col not in purchase_results.columns
]

if missing_predictions:
    st.error(
        "Prediction output is missing required columns: "
        + ", ".join(missing_predictions)
    )
    st.stop()


# --------------------------------------------------
# 4. Build customer-level dataset
# --------------------------------------------------

# Keep every purchase in purchase_results.
# For customer_results, use only the latest purchase per customer.

identified = purchase_results[
    purchase_results[customer_column].notna()
].copy()

customer_results = (
    identified
    .sort_values(
        date_column,
        kind="stable",
        na_position="first",
    )
    .drop_duplicates(
        subset=[customer_column],
        keep="last",
    )
    .copy()
)

purchase_counts = identified.groupby(customer_column).size()

customer_results["purchase_count_in_upload"] = (
    customer_results[customer_column].map(purchase_counts)
)

# Assign segments independently at each analysis level.
purchase_results = add_customer_segments(purchase_results)
customer_results = add_customer_segments(customer_results)


# --------------------------------------------------
# 5. Overview
# --------------------------------------------------

st.header("Commercial overview")

total_purchases = len(purchase_results)
total_customers = purchase_results[customer_column].nunique()
missing_customer_ids = purchase_results[customer_column].isna().sum()

col1, col2, col3 = st.columns(3)

col1.metric("Purchase rows scored", f"{total_purchases:,}")
col2.metric("Unique customers", f"{total_customers:,}")
col3.metric("Rows without customer ID", f"{missing_customer_ids:,}")

if missing_customer_ids:
    st.info(
        "Rows without a customer ID are included in purchase-level "
        "analysis but excluded from customer-level analysis."
    )


# --------------------------------------------------
# 6. Purchase-level KPIs
# --------------------------------------------------

st.header("Purchase-level predictions")

purchase_return_rate = (
    purchase_results["repeat_purchase_90d"].astype(bool).mean()
)

purchase_not_returning = (
    ~purchase_results["repeat_purchase_90d"].astype(bool)
).sum()

purchase_expected_spend = (
    purchase_results["expected_spend_next_90d"].sum()
)

purchase_value_weighted = purchase_results["value_weighted_spend"].sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Purchases scored", f"{total_purchases:,}")

col2.metric(
    "Share classified as predicted return",
    f"{purchase_return_rate:.1%}",
)

col3.metric(
    "Classified as predicted non-return",
    f"{purchase_not_returning:,}",
)

col4.metric(
    "Sum of purchase-level predicted expected spend",
    f"€{purchase_expected_spend:,.2f}",
)

st.metric(
    "Value-weighted predicted spend (purchase level)",
    f"€{purchase_value_weighted:,.2f}",
    help="Calibrated return probability x predicted spend if the customer returns, summed over every purchase.",
)
st.caption(
    "Value-weighted predicted spend = calibrated return probability x predicted spend if the customer returns (the spend model is applied "
    "to every purchase, also the predicted non-returners). It values customers by how likely and how large their "
    "return is, instead of the all-or-nothing decision used by the expected spend."
)

st.caption(
    "The purchase-level expected-spend sum includes separate forecasts "
    "for each purchase. It may count overlapping 90-day forecast windows "
    "for the same customer, so it should not be interpreted as unique "
    "customer-level revenue."
)

st.caption(
    "Segment cut-offs (purchase and customer level) are medians within the "
    "uploaded file: they are relative, not fixed thresholds."
)

show_segmentation(
    purchase_results,
    "Segment overview (purchases)",
)

show_recommendations(
    purchase_results,
    "purchases",
)


# --------------------------------------------------
# 7. Customer-level KPIs
# --------------------------------------------------

st.divider()
st.header("Customer-level predictions")

if customer_results.empty:
    st.info("No identified customers are available.")
else:
    customer_return_rate = (
        customer_results["repeat_purchase_90d"].astype(bool).mean()
    )

    customer_not_returning = (
        ~customer_results["repeat_purchase_90d"].astype(bool)
    ).sum()

    customer_expected_spend = (
        customer_results["expected_spend_next_90d"].sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Unique customers",
        f"{len(customer_results):,}",
    )

    col2.metric(
        "Share classified as predicted return",
        f"{customer_return_rate:.1%}",
    )

    col3.metric(
        "Classified as predicted non-return",
        f"{customer_not_returning:,}",
    )

    col4.metric(
        "Predicted spend across customers",
        f"€{customer_expected_spend:,.2f}",
    )

    st.metric(
        "Value-weighted predicted spend (customers)",
        f"€{customer_results['value_weighted_spend'].sum():,.2f}",
        help="Calibrated return probability x spend-if-returning of each customer's latest purchase, summed.",
    )
    st.caption(
        "Value-weighted predicted spend = return probability x predicted spend if the customer returns, "
        "summed over customers (latest purchase of each)."
    )

    st.caption(
        "Each customer is counted once, using the prediction from "
        "their latest uploaded purchase. This is the preferred view "
        "for customer-level commercial planning."
    )

    show_segmentation(
        customer_results,
        "Segment overview (customers)",
    )

    show_recommendations(
        customer_results,
        "customers",
    )

# --------------------------------------------------
# 7b. Ranked list for action
# --------------------------------------------------

st.divider()
st.header("Ranked list for action")

if customer_results.empty:
    st.info("No identified customers are available.")
else:
    incentive = add_incentive_segments(customer_results)
    incentive_summary = segment_summary(incentive)
    st.write(
        "Who to look at first: unlike the **Segment overview** above, which shows how the customers split into groups, this list orders them one by one "
        "by **value at risk** (the chance that the customer does *not* return, times what they would spend if they did). "
        "Each customer is counted once (latest uploaded purchase)."
    )
    st.write(
        "Business hypothesis for review: customers high on the list may be worth contacting; the model does not estimate "
        "the effect of an intervention."
    )
    for col, (_, seg) in zip(st.columns(3), incentive_summary.iterrows()):
        col.metric(
            seg["segment"],
            f"{int(seg['customers']):,} customers ({seg['share']:.0%})",
            f"value at risk €{seg['total_value_at_risk']:,.0f}",
            delta_color="off",
        )
    st.caption(
        "Likely to return = calibrated probability at or above the calibrated decision threshold. "
        "At risk and valuable = below the threshold and a predicted spend (if returning) in the top half of the scored customers. "
        "At risk, low value = below the threshold and the bottom half."
    )
    choice = st.selectbox("Show segment:", ["All", *incentive_summary["segment"]], index=0)
    shown_incentive = incentive if choice == "All" else incentive[incentive["segment"] == choice]
    incentive_table = shown_incentive.sort_values("value_at_risk", ascending=False)[
        [customer_column, "calibrated_probability", "calibrated_threshold", "spend_if_returning", "value_at_risk", "segment"]
    ].rename(columns={
        customer_column: "Customer ID",
        "calibrated_probability": "Probability of returning",
        "calibrated_threshold": "Decision threshold",
        "spend_if_returning": "Spend if returning (€)",
        "value_at_risk": "Value at risk (€)",
        "segment": "Segment",
    })
    st.dataframe(incentive_table, width="stretch", hide_index=True)
    st.caption(
        "Customer ID: the customer. Probability of returning: the calibrated chance of buying again within 90 days. "
        "Decision threshold: the probability from which the model says \"returns\". "
        "Spend if returning: the model's prediction of the spend if they do buy again. "
        "Value at risk: (1 - probability) x spend if returning. Segment: the group by the rule above. Click a column header to sort."
    )
    to_contact = incentive[incentive["segment"] == VALUABLE].sort_values("value_at_risk", ascending=False)
    contact_columns = [customer_column, "calibrated_probability", "calibrated_threshold", "spend_if_returning", "value_at_risk"] + \
        [c for c in ("spend_lower", "spend_upper") if c in to_contact.columns]
    st.download_button(
        f"Download the 'At risk and valuable' list ({len(to_contact):,} customers)",
        to_contact[contact_columns].to_csv(index=False).encode("utf-8"),
        file_name="at_risk_and_valuable_customers.csv",
        mime="text/csv",
        disabled=to_contact.empty,
    )

# --------------------------------------------------
# 8. Customer Explorer
# --------------------------------------------------

st.divider()
st.header("Customer Explorer")

st.write(
    "Explore individual customers, compare top customers, "
    "and analyse their historical purchase spending."
)

# Identify available purchase-value columns.
spend_options = [
    col for col in ["Total Liquido", "Total a Pagar"]
    if col in purchase.columns
]

if not spend_options:
    st.warning(
        "No recognised purchase-value column was found. "
        "Customer spending history cannot be displayed."
    )
else:
    # Let the user choose which purchase value to analyse.
    spend_column = st.selectbox(
        "Select purchase value:",
        spend_options,
        help=(
            "Choose the column that represents the value "
            "of an individual purchase."
        ),
    )

    # Prepare the original purchase data.
    history_data = purchase[
        [customer_column, date_column, spend_column]
    ].copy()

    history_data[date_column] = pd.to_datetime(
        history_data[date_column],
        errors="coerce",
    )

    history_data[spend_column] = pd.to_numeric(
        history_data[spend_column],
        errors="coerce",
    )

    history_data = history_data.dropna(
        subset=[customer_column]
    )

    # Calculate historical statistics for each customer.
    customer_history = (
        history_data.groupby(customer_column)
        .agg(
            total_purchases=(spend_column, "count"),
            total_historical_spend=(
                spend_column,
                "sum",
            ),
            average_purchase_value=(
                spend_column,
                "mean",
            ),
            first_purchase=(date_column, "min"),
            last_purchase=(date_column, "max"),
        )
        .reset_index()
    )

    if customer_history.empty:
        st.info("No customer purchase history is available.")

    else:
        # ------------------------------------------
        # Customer search
        # ------------------------------------------

        st.subheader("Search for a customer")

        search_id = st.text_input(
            "Enter customer ID:",
            placeholder="Type a customer ID...",
        )

        if search_id.strip():

            matching_customers = history_data[
                history_data[customer_column]
                .astype(str)
                .str.strip()
                == search_id.strip()
            ]

            if matching_customers.empty:
                st.warning("No customer found with that ID.")

            else:
                selected_id = matching_customers[
                    customer_column
                ].iloc[0]

                customer_purchases = (
                    matching_customers
                    .sort_values(
                        date_column,
                        ascending=True,
                    )
                )

                customer_stats = customer_history[
                    customer_history[customer_column]
                    == selected_id
                ].iloc[0]

                # Find the latest model prediction.
                latest_prediction = customer_results[
                    customer_results[customer_column]
                    == selected_id
                ]

                st.markdown(
                    f"### Customer: {selected_id}"
                )

                # Historical KPIs.
                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total purchases",
                    f"{int(customer_stats['total_purchases']):,}",
                )

                col2.metric(
                    "Total historical spend",
                    f"€{customer_stats['total_historical_spend']:,.2f}",
                )

                col3.metric(
                    "Average purchase value",
                    f"€{customer_stats['average_purchase_value']:,.2f}",
                )

                col1, col2 = st.columns(2)

                first_date = customer_stats["first_purchase"]
                last_date = customer_stats["last_purchase"]

                col1.metric(
                    "First recorded purchase",
                    first_date.strftime("%d/%m/%Y")
                    if pd.notna(first_date)
                    else "Unavailable",
                )

                col2.metric(
                    "Latest recorded purchase",
                    last_date.strftime("%d/%m/%Y")
                    if pd.notna(last_date)
                    else "Unavailable",
                )

                # Latest prediction.
                st.markdown("#### Latest model prediction")

                if not latest_prediction.empty:
                    latest_prediction = (
                        latest_prediction
                        .sort_values(
                            date_column,
                            na_position="first",
                        )
                        .iloc[-1]
                    )

                    col1, col2, col3 = st.columns(3)

                    shown_p, shown_t = format_probability_pair(
                        latest_prediction["calibrated_probability"], latest_prediction["calibrated_threshold"]
                    )
                    col1.metric(
                        "Return probability (calibrated)",
                        shown_p,
                        help=f"Decision threshold on the same scale: {shown_t}. The decision is taken on the raw "
                             f"score ({latest_prediction['return_probability']:.1%}, raw threshold {classifier['threshold']:.1%}); "
                             "the calibrated pair gives the same answer.",
                    )
                    col1.caption(
                        f"threshold {shown_t} -> "
                        + ("model classifies as predicted return" if latest_prediction["repeat_purchase_90d"] else "model classifies as predicted non-return")
                        + (" (right at the threshold)" if shown_p == shown_t else "")
                    )

                    col2.metric(
                        "Predicted conditional spend",
                        f"€{latest_prediction['spend_if_returning']:,.2f}",
                    )
                    if "spend_lower" in latest_prediction:
                        col2.caption(
                            f"{config.get('conformal', {}).get('level', 0.8):.0%} interval for a returning customer: "
                            f"€{latest_prediction['spend_lower']:,.0f} - €{latest_prediction['spend_upper']:,.0f}"
                        )

                    col3.metric(
                        "Predicted expected spend",
                        f"€{latest_prediction['expected_spend_next_90d']:,.2f}",
                    )

                    st.markdown("#### What influenced the model score?")
                    show_why_panel(purchase, latest_prediction.name, config)
                    st.markdown("#### Purchase history")
                    show_history_panel(purchase, latest_prediction.name, config)

                else:
                    st.info(
                        "No model prediction is available for this customer."
                    )

                # Historical spending chart.
                st.markdown("#### Historical spending")

                chart_data = (
                    customer_purchases
                    .dropna(subset=[date_column, spend_column])
                    .sort_values(date_column)
                    .set_index(date_column)[[spend_column]]
                )

                if not chart_data.empty:
                    st.line_chart(chart_data)
                else:
                    st.info(
                        "No dated purchase values are available "
                        "for the spending chart."
                    )

                # Historical purchase table.
                st.markdown("#### Previous purchases")

                purchase_table = (
                    customer_purchases[
                        [date_column, spend_column]
                    ]
                    .sort_values(
                        date_column,
                        ascending=False,
                        na_position="last",
                    )
                    .rename(
                        columns={
                            date_column: "Purchase date",
                            spend_column: "Purchase value",
                        }
                    )
                )

                st.dataframe(
                    purchase_table,
                    width="stretch",
                    hide_index=True,
                )

        else:
            st.info(
                "Enter a customer ID above to explore their "
                "purchase history and latest prediction."
            )

        # ------------------------------------------
        # Top 10 customers
        # ------------------------------------------

        st.divider()
        st.subheader("Top 10 customers")

        VALUE_WEIGHTED = "Value-weighted predicted spend"
        ranking_options = {
            VALUE_WEIGHTED: None,
            "Total historical spend": "total_historical_spend",
            "Number of purchases": "total_purchases",
            "Average purchase value": "average_purchase_value",
        }

        ranking_choice = st.selectbox(
            "Rank customers by:",
            list(ranking_options.keys()),
        )

        ranking_column = ranking_options[ranking_choice]

        if ranking_choice == VALUE_WEIGHTED:
            top_customers = (
                customer_results.sort_values("value_weighted_spend", ascending=False).head(10)
                [[customer_column, "return_probability", "calibrated_probability", "spend_if_returning", "value_weighted_spend", "repeat_purchase_90d"]]
                .rename(columns={
                    customer_column: "Customer ID",
                    "return_probability": "Return probability",
                    "calibrated_probability": "Calibrated probability",
                    "spend_if_returning": "Spend if returning",
                    "value_weighted_spend": "Value-weighted predicted spend",
                    "repeat_purchase_90d": "Model classifies as predicted return",
                })
            )
            st.dataframe(top_customers, width="stretch", hide_index=True)
            st.caption(
                "Value-weighted predicted spend = return probability x predicted spend if the customer returns, from the "
                "customer's latest uploaded purchase. This ranking is a model prediction. A customer is predicted to return when the "
                f"calibrated probability reaches the calibrated decision threshold ({calibrated_threshold(classifier):.1%})."
            )
        else:
            top_customers = (
                customer_history
                .sort_values(
                    ranking_column,
                    ascending=False,
                )
                .head(10)
                .copy()
            )

            top_customers = top_customers.rename(
                columns={
                    customer_column: "Customer ID",
                    "total_purchases": "Number of purchases",
                    "total_historical_spend": "Total historical spend",
                    "average_purchase_value": "Average purchase value",
                    "first_purchase": "First purchase",
                    "last_purchase": "Last purchase",
                }
            )

            st.dataframe(
                top_customers,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "Rankings are calculated from the actual purchase "
                "records in the uploaded file, not model predictions."
            )


# --------------------------------------------------
# 9. Detailed prediction tables
# --------------------------------------------------

st.divider()
st.header("Detailed predictions")

view = st.radio(
    "Choose analysis level:",
    ["Purchase-level", "Customer-level"],
    horizontal=True,
)

if view == "Purchase-level":
    displayed_results = purchase_results
    st.write(
        "Each row represents an individual purchase. "
        "Customers may appear multiple times."
    )
else:
    displayed_results = customer_results
    st.write(
        "Each customer appears once, using their latest purchase."
    )

if displayed_results.empty:
    st.info("No records available for this view.")
else:
    sort_by = st.selectbox(
        "Sort by:",
        [
            "expected_spend_next_90d",
            "return_probability",
            "spend_if_returning",
            date_column,
        ],
    )

    sorted_results = displayed_results.sort_values(
        by=sort_by,
        ascending=False,
        na_position="last",
    )

    st.dataframe(
        sorted_results,
        width="stretch",
        hide_index=True,
    )

    filename = (
        "purchase_predictions.csv"
        if view == "Purchase-level"
        else "customer_summary.csv"
    )

    st.download_button(
        f"Download {view.lower()} results",
        sorted_results.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# --------------------------------------------------
# 10. Download both datasets
# --------------------------------------------------

st.divider()
st.header("Export results")

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        "Download all purchase predictions",
        purchase_results.to_csv(index=False).encode("utf-8"),
        file_name="commercial_purchase_predictions.csv",
        mime="text/csv",
    )

with col2:
    st.download_button(
        "Download customer summary",
        customer_results.to_csv(index=False).encode("utf-8"),
        file_name="commercial_customer_summary.csv",
        mime="text/csv",
        disabled=customer_results.empty,
    )
