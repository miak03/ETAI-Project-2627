# Unseen commercial zones

*Earlier round: where this report says "deployed" classifier it means the random forest of that time; the final classifier is the logistic regression (see the README).*

Check made with `python reports/experiments/unseen_zones.py` (deployed models in `models/`, SHAP on the 986 Kaggle test purchases, background = 200 random
training rows, the same explanation as `reports/EXPLAINABILITY.md`).

## How many test rows have an unseen zone

| | Training (6,469 rows after cleaning) | Kaggle test (986 rows) |
|---|---|---|
| Zone 4 | 6,260 (96.8%) | 691 |
| Zone 2 | 151 | 77 |
| Zone 3 | 56 | 9 |
| Zone 6 / Zone 7 | 1 each | 0 |
| **Zone 1** | **never** | **189** |
| **Zone 5** | **never** | **20** |

- **209 of 986 test rows (21.2%) are in a zone that never appears in training** (two zones: Zone 1 with 189 rows, Zone 5 with 20). No row has a missing zone.
- All 209 have a **region that is seen in training** (209 of 209; none missing, none unseen), so a region-based fallback would have been possible for all of them.
- Only 3 of the 5 training zones have at least 30 rows (the `min_level_count`); Zones 6 and 7 (one row each) are already grouped into "other" in training, together with every unseen zone at prediction time.
- Training is dominated by one zone (96.8% in Zone 4), so the zone says very little about a purchase in the training data.

## How important is commercial_zone in the deployed models

| Model | Inputs after feature selection | commercial_zone an input? | SHAP rank | Share of the total mean \|SHAP\| |
|---|---|---|---|---|
| Classifier (random forest) | 27 | **no** (dropped by the feature selector in the refit **and** in the assessment run) | not applicable (its SHAP value is exactly 0) | **0%** |
| Regressor (linear regression) | 13 | **no** | not applicable | **0%** |

For comparison, the region of the customer (`commercial_region`) is rank 18 of 27 in the classifier with 1.85% of the mean |SHAP| and is not an input of the regressor.
The top 10 of the classifier (purchase_count_365d 13.0%, spend_365d 11.4%, prior_mean_gap_days 8.3%, prior_total_spend 7.3%, purchase_frequency 7.1%, prior_purchase_count 6.4%,
cost_ratio 5.4%, Total Desc_ Linha 5.2%, spend_90d 3.8%, spend_180d 3.7%) are all customer-history or basket features.

## Decision

The rule was: stop if `commercial_zone` is **not** in the top 10 **and** its share of the mean |SHAP| is **below 3%**. Both hold (it is not even an input, share 0%), so the grouped-by-zone
robustness test (current vs region fallback vs zone dropped) was **not run**: version (iii) "commercial_zone dropped" is what the deployed models already are, so there is nothing to compare.
The region-fallback option was not implemented.

## Paragraph for the report

> About 21% of the Kaggle test purchases are in two commercial zones that never appear in the training data. This is low risk for our predictions: the feature selection removed
> the commercial zone from both the classifier and the regressor, so neither model uses it (its SHAP importance is exactly zero), and the zone carries little information anyway because 97% of the
> training purchases are in a single zone. The unseen zones are mapped to a neutral "other" level before the selection, and the customer's commercial region, which is known for all of them, is the only
> geographic information the classifier uses (1.9% of its total importance). The result for these rows is therefore driven by the customer-history features, exactly as for the rest of the test set.

## Caveats

- This holds for the **deployed** models. The feature selector is refit on every retraining; if a future retraining keeps `commercial_zone`, run the check again (the script prints the answer in one line).
- "Not used" means not used by the final model; it does not say the unseen-zone customers behave like the others (zones 1 and 5 may differ in other ways). That cannot be tested with the training data, which has no purchase from those zones.
