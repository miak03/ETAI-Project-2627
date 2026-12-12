# Explainability of the final models

Models explained: the deployed **logistic regression** (will the customer return within 90 days? threshold 0.3576) and the deployed **linear regression** on log1p(spend) (how much will a returning customer spend?).
Everything comes from `python main.py explain` (settings: `explain` in `config.yaml`); the full tables are in [explain/summary.md](explain/summary.md), the plots in `explain/`. Global figures use the 986 purchases of `test.csv`; the reference ("background") is 200 random training rows.

**These explanations describe what the models do with the features. They do not show what causes a customer to return or to spend.** "Higher X" below always means "the model associates a higher X with a higher or lower score".

## How to read them

SHAP splits each prediction into one contribution per feature: **base value + sum of contributions = the model's output** (tested in `tests/test_explain.py`).

- **Classifier: log-odds.** The logistic regression adds up on the log-odds scale, `log(p / (1 - p))`. To read a contribution, take **exp**: it is a **multiplier of the odds** of returning. A contribution of +0.69 means the odds are x2; -0.69 means x0.5; 0 changes nothing.
  Odds are not probability: odds of 1 are 50%, odds of 2 are 67%, odds of 4 are 80%. The decision threshold, 35.8%, is -0.59 in log-odds. The base value is 1.21 (77% if converted); it is higher than a typical customer's score because a few very frequent buyers have very large log-odds and pull the average up.
- **Regressor: log1p(spend).** exp of a contribution is a **factor on the predicted spend** (+0.10 = x1.11). The base value corresponds to about 800 EUR.
- **Correlated features share the credit.** Many features measure nearly the same thing (purchases in the last 90, 180 and 365 days). Read the **groups** first, and do not read the sign of a single weaker feature on its own (see "Cross-checks").

## What drives the score of returning

![grouped](explain/classifier_group_bar.png)

**Recent activity dominates.** Mean size of each group's contribution (log-odds): recent activity **1.53**, purchase history 0.45, this purchase 0.37, the customer table (since when, region) 0.28, timing 0.14.

![features](explain/classifier_global_bar.png)

| Feature | mean \|SHAP\| | What the model associates with a higher score |
|---|---|---|
| purchase_count_365d (purchases in the last year) | 1.09 | more purchases. It is by far the largest: each extra purchase multiplies the odds by about 1.26; with none the contribution is -1.6, around 7 it is neutral, with 30 it is above +5 |
| prior_purchase_count | 0.53 | more earlier purchases (flat above the 99th percentile, where the values are clipped) |
| purchase_count_90d | 0.41 | more purchases in the last 90 days |
| Total Desc_ Linha (line discounts of this purchase) | 0.30 | a larger discount amount |
| customer_since_year | 0.23 | an **older** customer relationship (recent customers contribute less) |
| spend_365d | 0.15 | more spent in the last year |
| purchase_month_cos | 0.13 | purchases made around the middle of the year rather than around January |
| cost_ratio | 0.13 | a lower cost relative to the gross amount |

![beeswarm](explain/classifier_global_beeswarm.png)

A logistic regression is a straight line for each feature on the log-odds scale, so the dependence plots (`explain/classifier_dependence_*.png`) are lines: there are no thresholds or saturation effects except at the clipping limits.

## What drives the predicted spend (returning customers)

![grouped](explain/regressor_group_bar.png)

Groups: recent activity 0.35, purchase history 0.32, timing 0.15, context of the purchase 0.09, this purchase 0.06. **The predicted spend is mostly the customer's own spending level.**

| Feature | mean \|SHAP\| (log) | What the model associates with a higher predicted spend | Factor per typical step (inter-quartile range) |
|---|---|---|---|
| spend_365d | 0.28 | more spent in the last year | x1.45 |
| prior_mean_purchase_value | 0.19 | a larger average basket so far | x1.23 |
| purchase_frequency | 0.14 | buying more often | x1.14 |
| purchase_month_sin | 0.12 | a purchase in the second half of the year (lower for spring) | x0.74 |
| prior_max_purchase_value | 0.11 | a larger biggest basket | x1.14 |
| transport_method | 0.09 | delivery methods whose customers spent more in training | |
| customer_tenure_days | 0.08 | a longer relationship | x1.08 |
| cost_ratio | 0.06 | a lower cost relative to the gross amount | x0.88 |

![features](explain/regressor_global_bar.png)

## Three customers

**1. A frequent buyer** (`clf_case_loyal`): 253 earlier purchases, 28 in the last year. Score 100%, "returns". Largest contributions: 28 purchases in the last year (odds x117), 253 earlier purchases (x31), 7 in the last 90 days (x3.7), a large line discount (x2.6). Predicted spend if returning: 5,840 EUR.

![loyal](explain/clf_case_loyal.png)

**2. A brand-new customer** (`clf_case_new`): no earlier purchase. Score 11.5%, "does not return". Everything that is missing contributes against: no purchase in the last year (odds x0.20), a customer since 2025 (x0.58), no purchase in the last 90 days (x0.59), no earlier purchase (x0.63).
The model has little to say about a first purchase beyond "new customers return less often".

![new](explain/clf_case_new.png)

**3. A high-value customer just under the line** (`clf_case_retention`): one earlier purchase, of 11,030 EUR, three weeks ago. Score 34.9% against a threshold of 35.8%, so "does not return", with a predicted spend if returning of 4,683 EUR.
Only one purchase in the last year contributes against (odds x0.25), as does being a new relationship (x0.58). The large amount appears on both sides (spend_30d x2.24, spend_90d x0.53): these two overlapping windows hold the same 11,030 EUR, a good example of correlated features splitting the credit.
This is the kind of customer the dashboard lists for review: **a business hypothesis**, not a finding that a contact would change anything.

![retention](explain/clf_case_retention.png)

For the spend, the highest prediction (`reg_case_high_spender`, 29,158 EUR) is built from large factors that multiply: spend_365d of 56,077 EUR (x3.9), average basket of 3,465 EUR (x2.1), largest basket (x1.6). The typical returner (`reg_case_typical_spender`, 918 EUR) has only small factors on both sides.

## Where the models are wrong

- **A confident false "returns"** (`clf_case_hold_out_false_positive`): 276 earlier purchases, score 99.9%, did not return. Every activity feature points one way; nothing in the data indicates a stop.
- **A confident false "does not return"** (`clf_case_hold_out_false_negative`): no purchase in the past year (the last one 455 days ago), score 10.4%, returned.
- **Spend** (`reg_case_large_error`): the largest miss is a heavy buyer. A linear model on the log scale cannot follow extreme amounts, which is why the client shows an 80% interval next to every predicted spend (`CONFORMAL.md`).

## Cross-checks

1. **Permutation importance on the hold-out** (the score lost when a column is shuffled) agrees moderately with SHAP: rank correlation 0.68 with ROC-AUC and 0.53 with F1 for the classifier, 0.57 for the regressor.
   For both methods the top feature is the same (purchases in the last year; spend in the last year). The main disagreement is `customer_since_year` (4th by SHAP, last by permutation): other history features stand in for it when it is shuffled, so **do not rely on it** as an important driver.
2. **Coefficients**: the sign of every coefficient matches the direction of its SHAP values in both models. Some signs are not what one would expect from the raw data (`prior_total_spend` and `spend_90d` lower the score): with several overlapping spend and count features a linear model balances them against each other, so a single weak sign has no meaning on its own.
3. **LIME** on the same cases finds on average 3.3 of the top 5 features of SHAP, 3.3 of them with the same sign. But LIME's own trust checks are weak: its fidelity reaches 0.3 in only 5 of 13 cases (2 of 10 classifier cases), and its top 3 features are the same with three different random seeds in 6 of 13. Below a fidelity of about 0.3 a LIME explanation should not be trusted; use SHAP, which adds up to the model's output exactly.

The groups are defined in `config.yaml` (`explain.groups`). Recent activity and purchase history are tight groups (mean correlation inside 0.50 and 0.51, against 0.22 and 0.24 with other groups); "timing" and "this purchase" are groups by meaning more than by correlation (`explain/group_correlation.png`).

## Question 1: the three most important features, by permutation importance and by SHAP

Both are measured on the hold-out, with the same pipeline refit on the training part.

![two rankings, classifier](explain/rankings_classifier.png)

| Classifier | 1st | 2nd | 3rd |
|---|---|---|---|
| mean \|SHAP\| (log-odds) | purchase_count_365d (0.84) | prior_purchase_count (0.53) | purchase_count_90d (0.40) |
| permutation, ROC-AUC lost | purchase_count_365d (0.082) | prior_purchase_count (0.038) | purchase_count_90d (0.023) |
| permutation, F1 lost | purchase_count_365d (0.028 ± 0.006) | Total Desc_ Linha (0.017 ± 0.004) | prior_total_spend (0.013 ± 0.005) |

**Same order?** With ROC-AUC, yes (the third place is close: Total Desc_ Linha loses 0.022 against 0.023). With F1, only the first feature agrees. The reasons:

- **Metric against model scale.** SHAP measures how far a feature moves the score on the log-odds scale, for every customer. F1 only changes when a customer crosses the threshold. A large push on a customer who is already near 100% moves SHAP a lot and F1 not at all. ROC-AUC, which looks at the whole ordering, sits in between and agrees with SHAP at the top.
- **Noise.** Apart from the first, the F1 losses are within about two standard deviations of each other, so their order is not reliable.
- **Correlated features share the credit.** When one history feature is shuffled, others that carry nearly the same information stand in for it, so permutation importance comes out small. The clearest case is `customer_since_year`: 4th by SHAP, no loss at all when shuffled.

![two rankings, regressor](explain/rankings_regressor.png)

For the **spend model** the first feature agrees (spend_365d). After it SHAP has purchase_month_sin and purchase_frequency, while permutation has prior_mean_purchase_value and prior_std_purchase_value. SHAP works on log1p(spend), where the season multiplies every customer's prediction by some factor; permutation is scored as RMSE in EUR, which is dominated by big spenders, so the features that set the size of a large basket count for more. The two basket features are also strongly correlated (rho 0.94) and share the SHAP credit.

## Question 2: two customers, with SHAP and with LIME

SHAP shows contributions on the log-odds scale; LIME fits a small straight-line model around the customer on the probability scale. So compare **which features and which direction**, not the sizes of the bars.

**A high probability: the frequent buyer (100%)**

![loyal](explain/person_loyal.png)

- **SHAP, in plain words:** the model scores this customer as almost certain to return mainly because they bought 28 times in the last year, 253 times before, and 7 times in the last 90 days; a large line discount on this purchase adds to it.
- **LIME:** names the same four features, all in the same direction.
- **Do they agree?** Yes, on the main features.
- **Is LIME to be trusted?** Its fidelity is 0.64, above 0.3, and the top 3 are the same with all seeds. But its straight line predicts 1.42, an impossible probability, where the model says 1.00. Trust its list of features and their direction, not its numbers.

**A low probability: the brand-new customer (11.5%)**

![new](explain/person_new.png)

- **SHAP, in plain words:** the model scores this customer low because there is no purchase in the last year or the last 90 days, no earlier purchase at all, and they became a customer only in 2025.
- **LIME:** names the same four features, all against returning.
- **Do they agree?** Yes, on the main four (they differ in the fifth: SHAP has cost_ratio, LIME the line discount).
- **Is LIME to be trusted?** No: fidelity 0.27, just under 0.3, and its line predicts 22.5% where the model says 11.5%. It happens to tell the same story here, but the check says not to rely on it.

The same side-by-side view for a customer just under the threshold is in `explain/person_retention.png` (fidelity 0.25: not to be trusted, and LIME shares only 1 of SHAP's top 5 features). In short: **SHAP is the explanation we use; LIME is a second opinion that often fails its own quality check on this model.** A likely reason is that LIME replaces each value by "in the same quartile or not" and keeps five features, a crude stand-in for an S-shaped probability.

## In plain language, for the business

- **Who the model expects back:** customers who bought often in the past year, have bought many times before and have been customers for longer. First-time buyers get low scores, because there is little to go on.
- **How much the model expects them to spend:** roughly what they have been spending: last year's total and their usual basket.
- **What to do with it (hypotheses for review):** look first at customers with a high predicted spend and a score under the threshold (the dashboard's ranked list), and treat first purchases as an open question to follow up. Whether a discount or a contact changes their behaviour is something only a controlled test can tell; these models do not estimate it.
- **Reasons next to each prediction:** the spend predictions file lists the three features that moved each customer's score the most (`reason_1` to `reason_3`).
- **How far to trust it:** the ranking of customers is useful (hold-out ROC-AUC 0.80); single predictions can be confidently wrong, and the spend of one customer is very uncertain (the 80% interval typically spans several times the point estimate).
