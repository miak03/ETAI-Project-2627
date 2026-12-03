# Drift alarm: how different is test.csv from the training data?

Reproduce: `python main.py predict` prints the alarm; `python reports/experiments/drift_check.py [config]` gives the full tables (output: `reports/experiments/drift_check_output.txt`). Code: `src/drift.py`.
The numbers below come from a classifier trained with the current config in a temporary folder (`reports/_work/final/`: logistic regression, 27 features kept); the deployed `models/` were not changed.

## What is measured

At train time the saved classifier stores, for every feature it uses, the **decile bin edges** of the training values and the **share of rows in each bin** (categorical features: the share per level; missing values and unseen levels get their own bin).
For new data the **Population Stability Index** of a feature is `sum over bins of (new share - training share) x ln(new share / training share)`: 0 means the same distribution, and the usual rule of thumb (from credit scoring) is **< 0.1 stable, 0.1 to 0.25 moderate, >= 0.25 large shift**.
Besides the features, `predict` compares the share of predicted returners with the training return rate.

## test.csv against the training data (986 rows against 6,469)

**11 of the 27 features have a large shift, 9 a moderate one, 7 are stable**, and the share of predicted returners is **72.0%** against a training return rate of 56.0% (the model predicted 62.3% returners on its own training part).

| Feature | PSI | Shift | What changed (median, training -> test) |
|---|---|---|---|
| prior_total_spend | 0.562 | large | 6,754 -> 25,187 EUR |
| prior_purchase_count | 0.502 | large | 11 -> 28 purchases |
| prior_max_purchase_value | 0.402 | large | 1,756 -> 3,198 EUR (missing 10.0% -> 2.8%) |
| recency_ratio | 0.401 | large | 0.06 -> 0.03 |
| customer_since_year | 0.381 | large | 2015 -> 2017 |
| Total Desc_ Linha | 0.361 | large | 13 -> 77 EUR |
| prior_mean_purchase_value | 0.355 | large | 716 -> 895 EUR |
| gap_regularity | 0.319 | large | 0.83 -> 0.80 (missing 21.9% -> 7.0%) |
| prior_std_gap_days | 0.288 | large | |
| purchase_month_cos | 0.273 | large | (calendar: see below) |
| cost_ratio | 0.258 | large | |
| prior_mean_gap_days | 0.223 | moderate | |
| spend_365d | 0.212 | moderate | |
| commercial_region | 0.187 | moderate | |
| purchase_frequency | 0.159 | moderate | |
| purchase_count_365d | 0.149 | moderate | |
| days_since_previous_purchase, avg_item_value, avg_recent_order_value, spend_180d | 0.135, 0.132, 0.105, 0.100 | moderate | |
| the other 7 (tax_rate, spend_90d, spend_30d, purchase_count_180d, recent_activity_ratio, purchase_count_90d, purchase_dayofweek_sin) | 0.012 - 0.060 | stable | |

## How to read it

- **Most of the shift is the customers getting older, not behaviour changing.** The features with the largest PSI are the ones that accumulate: total spend so far, number of purchases so far, the largest purchase so far, the mean and spread of the gaps. Every customer's counters only go up, and the test period starts 98 days after the
  training data ends and runs for 16 months, so the test customers have a longer history than the typical training row (median 28 earlier purchases vs 11). The same reason explains `customer_since_year`, `recency_ratio` and `gap_regularity` (they are built from history columns) and the fact that fewer history values are missing (new customers become rarer).
- **There is also a change in the level of spending and of the baskets**: `spend_365d` (PSI 0.21), `Total Desc_ Linha` (0.36, larger discounts) and `avg_item_value` (0.13) moved. That matches the **spend drift** found elsewhere (returners spend 13% to 70% more in later CV folds and 19% more in the hold-out than in the training part, `REGRESSOR_BIAS.md`).
- **The calendar features are not drift.** `purchase_month_cos` is large only because the test period covers May to October twice and November to April once, while the training data covers every month evenly; the by-quarter table below shows huge PSI for it for the same reason (a quarter contains only three months).
- **The returner share rises from 62% (training, predicted) to 72% (test, predicted)**: the model sees more loyal-looking customers (long histories) and says "returns" more often. The training return rate of 56% is lower than both because the F1-optimal threshold favours recall (it over-predicts on purpose).
  We cannot say who is right without test labels; it is the number to compare with the real return rate when it is known.

PSI by quarter of the test period (rows; moderate and large counts out of 27 features; quarters with few rows are noisy, and the 2026Q4 quarter has 14 rows):

| Quarter | Rows | Moderate | Large | Mean PSI | Predicted returners |
|---|---|---|---|---|---|
| 2025Q2 | 56 | 9 | 16 | 0.59 | 71.4% |
| 2025Q3 | 217 | 10 | 9 | 0.41 | 74.2% |
| 2025Q4 | 192 | 5 | 15 | 0.41 | 64.6% |
| 2026Q1 | 175 | 8 | 12 | 0.47 | 67.4% |
| 2026Q2 | 129 | 5 | 19 | 0.72 | 82.9% |
| 2026Q3 | 203 | 7 | 12 | 0.43 | 72.4% |

(The drift is there from the first quarter on and does not grow steadily through the 16 months: a good part of it is the jump over the 98-day gap and the seasonal mix of each quarter, not a slow trend.)

## What it means for the model, and the link to walk-forward retraining

- The alarm fires ("large drift, retrain"), and it should be taken as **"look at the data"**, not as "the predictions are wrong". PSI rules of thumb come from credit scoring, where inputs rarely accumulate; here the history features drift by construction.
- **Retraining on recent data is the usual answer, and we tested it** (`WALK_FORWARD.md`): on our hold-out, retraining every month (training rows at least 98 days old) changed the ROC-AUC by +0.002 and the F1 by about -0.004 (not significant) for the tuned model, and only narrowed the spend underestimate from 72% to 77% of the real mean.
  So a large PSI on the history features did not translate into a loss in accuracy for the model we deploy: it ranks customers by relative loyalty, which survives a uniform ageing of the history.
- A fairer alarm for later: leave out (or compare within the same customer age) the features that accumulate by construction, and the calendar features; then the remaining drift would be behavioural (spend level, discounts, baskets).
- The walk-forward Kaggle candidate (switched off, pending the TA's approval) is the way to give the model recent labels; it changes 10 of 986 predictions compared with `Version14`.
