# Drift alarm: how different is test.csv from the training data?

Reproduce: `python main.py predict` prints the alarm; `python reports/experiments/drift_check.py [config]` gives the full tables (output: `reports/experiments/drift_check_output.txt`). Code: `src/drift.py`.
The numbers below come from a classifier trained with the config of the review round in a temporary folder (`reports/_work/final/`: logistic regression, 27 features kept; the alarm list is `drift.alarm_features` of the current `config.yaml`); the deployed `models/` were not changed.

## What is measured

At train time the saved classifier stores, for every feature it uses, the **decile bin edges** of the training values and the **share of rows in each bin** (categorical features: the share per level; missing values and unseen levels get their own bin).
For new data the **Population Stability Index** of a feature is `sum over bins of (new share - training share) x ln(new share / training share)`: 0 means the same distribution, and the usual rule of thumb (from credit scoring) is **< 0.1 stable, 0.1 to 0.25 moderate, >= 0.25 large shift**.
Besides the features, `predict` compares the share of predicted returners with the training return rate.

**Which features decide the alarm.** The first version fired on every feature and flagged 11 of 27 as large. Most of those are history counters that grow by construction as customers get older (`prior_total_spend`, `prior_purchase_count`, ...), so a large PSI there is not a change in behaviour.
The "retrain?" verdict (in `predict` and the dashboard) now uses only the **behaviour features** listed in `config.yaml` under `drift.alarm_features` (17 of the 27 features this classifier keeps): rates, ratios, recency, rolling 30-365 day windows, the discount/tax/cost amounts and the basket of the purchase itself.
The cumulative history features, the calendar features and the customer profile (region) are still computed and shown, in a second table, marked "expected to grow over time, not used for the alarm".

## test.csv against the training data (986 rows against 6,469)

**Verdict: the alarm still fires, but on four behaviour features, not on eleven.** Behaviour features: **4 large, 7 moderate, 6 stable** (out of 17). History / calendar / profile features (not used for the alarm): 7 large, 2 moderate, 1 stable (out of 10).
The share of predicted returners is **72.0%** against a training return rate of 56.0% (the model predicted 62.3% returners on its own training part).

**Behaviour features (these decide the alarm)**

| Feature | PSI | Shift | What changed (training -> test) |
|---|---|---|---|
| recency_ratio | 0.401 | large | median 0.06 -> 0.03; missing 9.4% -> 2.2% |
| Total Desc_ Linha | 0.361 | large | line discounts, median 13 -> 77 EUR (mean 112 -> 262) |
| gap_regularity | 0.319 | large | median 0.83 -> 0.80; missing 21.9% -> 7.0% |
| cost_ratio | 0.258 | large | median 0.45 -> 0.32 |
| spend_365d | 0.212 | moderate | median 2,322 -> 5,321 EUR |
| purchase_frequency | 0.159 | moderate | missing 9.3% -> 2.2% |
| purchase_count_365d | 0.149 | moderate | median 3 -> 4 |
| days_since_previous_purchase | 0.135 | moderate | median 57 -> 62 days; missing 9.4% -> 2.2% |
| avg_item_value | 0.132 | moderate | median 36.7 -> 47.0 EUR |
| avg_recent_order_value | 0.105 | moderate | |
| spend_180d | 0.100 | moderate | |
| tax_rate, spend_90d, spend_30d, purchase_count_180d, recent_activity_ratio, purchase_count_90d | 0.013 - 0.060 | stable | |

**History, calendar and profile features (expected to grow over time, not used for the alarm)**

| Feature | PSI | Shift | Why it moves by construction |
|---|---|---|---|
| prior_total_spend | 0.562 | large | cumulative: median 6,754 -> 25,187 EUR |
| prior_purchase_count | 0.502 | large | cumulative: median 11 -> 28 purchases |
| prior_max_purchase_value | 0.402 | large | running maximum; missing 10.0% -> 2.8% |
| customer_since_year | 0.381 | large | the customers are older: median 2015 -> 2017 |
| prior_mean_purchase_value | 0.355 | large | built from the cumulative columns |
| prior_std_gap_days | 0.288 | large | needs a long history |
| purchase_month_cos | 0.273 | large | calendar mix of the test period, not drift (see below) |
| prior_mean_gap_days | 0.223 | moderate | needs a long history |
| commercial_region | 0.187 | moderate | customer profile (who is in the data) |
| purchase_dayofweek_sin | 0.012 | stable | |

## How to read it

- **Which behaviour features drift.** Two groups. (1) **The level of the purchase**: line discounts (`Total Desc_ Linha`, PSI 0.36, median 13 -> 77 EUR), `avg_item_value`, `spend_365d`, `purchase_count_365d` all moved up. That matches the **spend drift** found elsewhere
  (returners spend 13% to 70% more in later CV folds and 19% more in the hold-out than in the training part, `REGRESSOR_BIAS.md`) and is a real change in what customers buy. (2) **The ratios built on the history** (`recency_ratio`, `gap_regularity`, `purchase_frequency`, `days_since_previous_purchase`):
  their PSI is mostly the missing share falling from 9-22% to 2-7% (the test customers have a longer history, so these ratios can be computed for more rows) and the same ageing effect; PSI counts a change in the missing share as a shift. So even the behaviour list is not clean: `recency_ratio` and `gap_regularity` are partly ageing artefacts, and `cost_ratio` (0.45 -> 0.32) is a change in the mix of products, not clearly in behaviour.
  We kept them in the list because they describe how a customer buys, not how long they have bought; take the verdict as "behaviour has shifted somewhat, mainly in the size of the purchases".
- **Dropping the history features removes most of the alarm but not all of it**: 7 of 11 large features, and with them the headline reason ("the customers got older"). The remaining four are the ones to look at.
- **The calendar features are not drift.** `purchase_month_cos` is large only because the test period covers May to October twice and November to April once, while the training data covers every month evenly; a quarter contains only three months, so the by-quarter table shows huge PSI for it for the same reason (it is not in the alarm list).
- **The returner share rises from 62% (training, predicted) to 72% (test, predicted)**: the model sees more loyal-looking customers (long histories) and says "returns" more often. The training return rate of 56% is lower than both because the F1-optimal threshold favours recall (it over-predicts on purpose).
  We cannot say who is right without test labels; it is the number to compare with the real return rate when it is known.

PSI by quarter of the test period (rows; moderate and large counts among the 17 behaviour features; quarters with few rows are noisy, and the 2026Q4 quarter has only 14 rows, ignore it):

| Quarter | Rows | Moderate | Large | Mean PSI | Predicted returners |
|---|---|---|---|---|---|
| 2025Q2 | 56 | 7 | 9 | 0.32 | 71.4% |
| 2025Q3 | 217 | 8 | 2 | 0.16 | 74.2% |
| 2025Q4 | 192 | 5 | 5 | 0.18 | 64.6% |
| 2026Q1 | 175 | 7 | 4 | 0.22 | 67.4% |
| 2026Q2 | 129 | 4 | 11 | 0.36 | 82.9% |
| 2026Q3 | 203 | 7 | 3 | 0.16 | 72.4% |

(The behaviour drift does not grow steadily through the 16 months; 2026Q2 is the strongest, with the largest discounts, and it is also the quarter where the model predicts the most returners, 82.9%.)

## What it means for the model, and the link to walk-forward retraining

- The alarm fires ("large behaviour drift, retrain"), and it should be taken as **"look at the data"**, not as "the predictions are wrong". PSI rules of thumb come from credit scoring, where inputs rarely accumulate; here even some behaviour ratios are partly ageing effects.
- **Retraining on recent data is the usual answer, and we tested it** (`WALK_FORWARD.md`): on our hold-out, retraining every month (training rows at least 98 days old) changed the ROC-AUC by +0.002 and the F1 by about -0.004 (not significant) for the tuned model, and only narrowed the spend underestimate from 72% to 77% of the real mean.
  So a large PSI on the history features did not translate into a loss in accuracy for the model we deploy: it ranks customers by relative loyalty, which survives a uniform ageing of the history.
- This is the "fairer alarm" the first version proposed: the features that accumulate by construction and the calendar features no longer count. The remaining drift is behavioural (discounts, spend level, baskets) plus the ageing effect on the ratios described above.
- The walk-forward Kaggle candidate (switched off, pending the TA's approval) is the way to give the model recent labels; it changes 10 of 986 predictions compared with `Version14`.
