# Check of `derive_columns` (recovering missing values from identities of the same row)

*Earlier round: where this report says "deployed" classifier it means the random forest of that time; the final classifier is the logistic regression (see the README).*

Reproduce: `python reports/experiments/make_config.py derive_on`, `... derive_off "data.derive_columns=[]"`, `python main.py train --config reports/_work/<name>/config.yaml`
for both, then `python reports/experiments/derive_check.py` (its output is saved in `reports/experiments/derive_check_output.txt`). The two runs used temporary configs that write
to `reports/_work/`; the deployed `models/` and `results/` were not touched. Everything except `derive_columns` is identical (same seeds, same date-gap folds, same tuning, automatic model choice).

## What derive_columns does, in simple words

Some columns are tied to other columns of the *same row* by an exact rule, for example "the customer's tenure is the sum of the gaps between their purchases plus the days since the
last one". When one value of such a rule is missing but the others are present, the missing value can be calculated instead of guessed. Six small rules do this (days since the previous purchase,
mean gap between purchases, spend in the last 365 days, largest earlier purchase). It uses only the row itself (no other customer, no future), it only fills holes (never overwrites), and every
rule was checked to hold exactly on all rows where both sides are known.

## 1. Order of operations: is a "was missing" flag set before or after the recovery?

- **Today there is no missing-value flag at all.** `config.yaml` has no engineered feature of type `missing`, and the imputer does not add indicator columns. The only place such a flag
  could come from is the `missing` feature type in `src/features.py`.
- That code runs in `build_X`, which runs **after** `clean_data` (where `derive_columns` is applied). So a flag created there is computed after the recovery: **a recovered value gets
  flag 0**, a value that could not be recovered keeps flag 1. Demonstration on the training data (a flag built from the cleaned columns): `days_since_previous_purchase` 611 flags with derive on
  vs 812 with derive off; `prior_mean_gap_days` 1,056 vs 1,259; `spend_365d` 156 vs 264; `prior_max_purchase_value` 645 vs 648.
- Conclusion: the order is **right**; nothing to fix. (If flags are added later, keep them in `feature_engineering`, i.e. after the cleaning, and they will behave correctly.) I changed nothing.

## 2. How many values are recovered

| Column | Training (6,534 raw rows, 6,469 after cleaning) | Kaggle test (986 rows) |
|---|---|---|
| days_since_previous_purchase | 201 | 32 |
| prior_mean_gap_days | 203 | 32 |
| spend_365d | 108 | 5 |
| prior_max_purchase_value | 3 | 0 |
| **Total** | **515 values in 510 rows (7.9% of the rows)** | **69 values in 69 rows (7.0%)** |

Missing values left per column (training, derive off -> on): days_since_previous_purchase 812 -> 611, prior_mean_gap_days 1,259 -> 1,056, spend_365d 264 -> 156, prior_max_purchase_value 648 -> 645.
On the test set: 54 -> 22, 78 -> 46, 41 -> 36, 28 -> 28. (What is left is mostly not recoverable: 603 of the 611 remaining missing `days_since_previous_purchase` and 603 of the 645 missing `prior_max_purchase_value` are first-time customers with no history; the mean gap is also undefined for customers with a single earlier purchase; the 156 missing `spend_365d` are returning customers whose windows leave the value undetermined.)

## 3. Full training, on vs off

| | derive on (config.yaml, = deployed) | derive off |
|---|---|---|
| Chosen classifier | random forest | random forest |
| Threshold | 0.5533 | 0.5468 |
| CV F1 per fold (5 date-gap folds) | 0.7878, 0.7423, 0.7541, 0.7459, 0.7340 | 0.7822, 0.7423, 0.7481, 0.7513, 0.7322 |
| CV F1 mean ± std | **0.7528 ± 0.0209** | 0.7512 ± 0.0188 |
| CV ROC-AUC mean ± std | 0.7861 ± 0.0177 | 0.7854 ± 0.0182 |
| Hold-out F1 | **0.7912** | 0.7868 |
| Hold-out ROC-AUC | **0.8011** | 0.7969 |
| Chosen regressor | linear regression | linear regression |
| Regressor CV RMSE (EUR) | 2,126.6 ± 246.8 | 2,137.9 ± 261.1 |
| Regressor hold-out RMSE / MAE / R² | 2,320.3 / 1,224.0 / 0.4987 | **2,311.8 / 1,219.9 / 0.5024** |
| Predicted returners on the Kaggle test set | 786 | 786 |

(The "on" run reproduces the deployed models exactly: same threshold and hold-out scores.)

**Kaggle test rows whose predicted class changes between the two trained pipelines: 18 of 986 (1.8%): 9 go from "returns" to "does not", 9 the other way.**
None of the 18 is one of the 69 rows with a recovered value, so these flips come from the two runs tuning slightly different models (different threshold and hyperparameters), not from the
recovered values themselves. To isolate the recovered values, I scored the test set with the *same* (derive on) models, cleaned with derive on vs off: the probability of the 69 touched rows moves
by 0.018 on average (at most 0.083) and **no predicted class changes (0 of 986)**.

## 4. Paired comparison of the per-fold F1 (same folds)

| Model | on | off | difference per fold (on - off) | mean | on wins | p, corrected paired t-test | p, plain paired t-test |
|---|---|---|---|---|---|---|---|
| random forest (the chosen one) | 0.7528 ± 0.0209 | 0.7512 ± 0.0188 | +0.0056, 0.0, +0.0061, -0.0053, +0.0018 | +0.0016 | 3/5 | 0.70 | 0.48 |
| logistic regression | 0.7493 ± 0.0247 | 0.7464 ± 0.0169 | +0.0101, +0.0105, -0.0068, +0.0136, -0.0126 | +0.0029 | 3/5 | 0.78 | 0.61 |
| hist. gradient boosting | 0.7502 ± 0.0236 | 0.7524 ± 0.0170 | +0.0082, -0.0055, -0.0076, +0.0028, -0.0088 | -0.0022 | 2/5 | 0.74 | 0.54 |
| xgboost | 0.7567 ± 0.0146 | 0.7557 ± 0.0200 | -0.0092, +0.0089, -0.0023, +0.0048, +0.0028 | +0.0010 | 3/5 | 0.87 | 0.76 |
| lightgbm | 0.7501 ± 0.0220 | 0.7520 ± 0.0193 | -0.0072, +0.0049, -0.0065, +0.0139, -0.0147 | -0.0019 | 2/5 | 0.85 | 0.72 |

(The corrected test is Nadeau & Bengio's, with validation/train ratio 0.509.) **No difference is significant**: the mean differences are between -0.002 and +0.003 F1, the per-fold differences
go both ways (about ±0.01), and the smallest p-value is 0.48. With five folds only a large difference could be detected, so this is "no measurable effect", not proof of "no effect".

## Recommendation: keep `derive_columns` on

- It makes **no measurable difference** to F1, ROC-AUC or the spend error (all differences are inside the noise, and the sign changes between folds, models and between CV and hold-out: the
  hold-out F1 is +0.004 and ROC-AUC +0.004 with it, the regressor hold-out RMSE is 8 EUR worse but its CV RMSE is 11 EUR better).
- It is **safe**: the recovered values are exact (identities that hold on every complete row), use only the row itself, and cannot leak information from other customers or from the future;
  with the same models, they change the probability of 69 test rows by 0.02 on average and no decision.
- It replaces guessing (the median imputer) by the true value for 7.9% of the rows at no cost, which is the more defensible data to hand to the report. If the team prefers the simplest
  pipeline, switching it off would also be fine statistically; there is just no evidence for a benefit in accuracy.
- The flag order (section 1) is correct, so no fix is proposed.
