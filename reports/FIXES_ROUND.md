# Review round: fixes and what they did to the model

Every fix that can change the model was measured before and after on the date-gap folds (deployed settings, the threshold from out-of-fold probabilities only), with the hold-out reported next to it and a paired test on the per-fold scores.
The rule: adopt a fix if it is **not worse beyond noise** (paired p >= 0.05 or better), otherwise keep the old behaviour and say why. The deployed models in `models/` were not retrained (the user retrains once at the end); the measurements use temporary configs and models under `reports/_work/`.
The scripts and their raw output are in `reports/experiments/` (`fix_check.py`, `class_weight_check.py`, `ensemble_check.py`, `config_usage.py`).

| | Fix | Adopted? | Before -> after (CV on the date-gap folds, hold-out) |
|---|---|---|---|
| A1 | Drop `document_series` from the model inputs | **yes** | CV F1 0.7528 -> 0.7544 (paired p = 0.52); hold-out F1 0.7912 -> 0.7882, ROC-AUC 0.8011 -> 0.8003 |
| A2 | One preprocessing / feature-selection block for the regressor too | **tested, reverted** (H1) | CV RMSE 2,130 -> 2,234 EUR (p = 0.34); hold-out RMSE 2,320 -> 2,332, MAE 1,224 -> 1,253, R² 0.4987 -> 0.4939; worse in 4 of 5 folds, so the regressor keeps its own settings; `auto` picks linear regression again |
| A3 | Class weights: none for all vs balanced for all | **none** | auto picks logistic regression both ways: CV F1 0.7516 (none) vs 0.7472 (balanced), paired p = 0.29; the old mixed setting picked the random forest (CV F1 0.7532, hold-out 0.7885) |
| A4 | Ensemble re-test with 10 folds | **no** (rule not met) | CV F1 +0.0047, paired p = 0.25; hold-out F1 0.7942 vs 0.7800; `pool_holdout_threshold: false`, config comment rewritten |
| A5 | Remove `regression.smearing` and its code | **yes** | no model effect (the switch was off); `regression.bias_correction` covers the method |
| A6 | Rows without a `purchase_date` | explicit drop + counter | no change: all 65 were blank/duplicate rows already dropped (6,469 rows before and after) |
| A7 | Rename `src/signal.py` and `src/evaluate.py` | **yes** | no model effect; `signal_check.py` no longer shadows the built-in module, `metrics.py` is no longer confused with `commands/evaluate.py` |
| A8 | Config keys nobody reads | audited | every key is read; `test_set.random_state` only when `cv.temporal` is false (kept, commented) |

## A1: document_series is a time proxy

In the training data series 3 appears only up to 2021 (it is the only series before 2017), series 1 in 2017-2021, series 2 from 2021; **every Kaggle test row is series 2**. So the column mostly says "when", and the model learns "series 2 = recent" from at most four years of data and applies it to a test set where all rows say so.
Dropped through `data.drop_columns`. Measured with the deployed random forest settings (rebuilt for the 51 remaining inputs): per-fold F1 0.7878, 0.7423, 0.7541, 0.7459, 0.7340 -> 0.7907, 0.7510, 0.7488, 0.7478, 0.7339 (differences +0.0029, +0.0088, -0.0053, +0.0018, -0.0001, mean +0.0016, p = 0.52); hold-out F1 0.7912 -> 0.7882 (-0.003, inside the noise of a 1,298-row hold-out).

## A2: the regressor with the classification settings (tested, then reverted)

The regression block used its own preprocessing (categories filled with the most frequent level, no grouping of rare levels) and feature selection (`min_votes` 2) with no documented reason. With the classification settings (a "missing" level, levels under 30 rows grouped, `min_votes` 1) the deployed linear regression gets
CV RMSE per fold 2,348 / 2,306 / 2,076 / 2,176 / 1,744 -> 2,449 / 2,737 / 1,919 / 2,288 / 1,776 (mean +104 EUR, paired p = 0.34, corrected 0.60) and hold-out RMSE 2,320 -> 2,332 (MAE 1,224 -> 1,253).
The first decision was to unify them, because the difference was inside the noise. **That decision was reverted (H1):** the point estimate is worse in four folds out of five and on the hold-out, there is nothing in favour of the unified block except simplicity,
and the regressor is the model whose error is shown to customers. The regressor keeps its own `regression.preprocessing` and `regression.feature_selection` (most-frequent categories, no rare-level grouping, `min_votes` 2); the config comment gives the measurement.
With these settings, a temporary regression training (`reports/_work/h1/`) selects, by the one-standard-error rule on CV RMSE:

| Regressor | CV RMSE (EUR) | Chosen |
|---|---|---|
| ridge | 2,046 ± 233 | best score |
| hist_gradient_boosting | 2,109 ± 263 | |
| xgboost | 2,121 ± 287 | |
| **linear_regression** | **2,130 ± 241** | **yes** (simplest within one standard error: cut-off 2,151) |
| lightgbm | 2,165 ± 168 | |
| random_forest | 2,230 ± 209 | |

Hold-out of the chosen linear regression: RMSE 2,320, MAE 1,224, R² 0.499 (unchanged from the deployed model; ridge would give 2,340 / 1,238 / 0.490, so the extra CV gain of ridge does not show on the hold-out).

## A3: class weights

`class_weight: balanced` was set for logistic regression, random forest and LightGBM only, on top of the customer weighting. Full automatic selection (all five candidates tuned, one-standard-error rule on CV F1) three ways:

| Weighting | Chosen model | CV F1 of the chosen model | Hold-out F1 / ROC-AUC |
|---|---|---|---|
| mixed (as it was) | random forest | 0.7532 ± 0.0199 | 0.7885 / 0.7994 |
| **none for all** | logistic regression | 0.7516 ± 0.0195 | 0.7834 / 0.7957 |
| balanced for all (XGBoost: `scale_pos_weight` = n_neg / n_pos) | logistic regression | 0.7472 ± 0.0152 | 0.7897 / 0.7958 |

None vs balanced-for-all: per fold -0.0136, -0.0090, -0.0019, -0.0044, +0.0074 (balanced - none), mean -0.0043, p = 0.29; none is the better (and the simpler), so **none for all**. Consequence: `auto` now picks the logistic regression instead of the random forest (the two are inside one standard error; the random forest has the best CV F1 without weights, 0.7574, but the rule takes the simplest within one standard error).
The classifier that results is slightly lower on the hold-out (0.7834 vs 0.7885, noise) but needs no threshold gymnastics beyond the out-of-fold one.

## A6: the 65 rows without a purchase date

All 65 raw rows without a date have **every feature missing**: only `customer_id`, `ID` and the label (and 16 of them are exact duplicates of each other) are set. 10 are removed as exact duplicates and the other 55 as blank rows, so they never reached the cross-validation, the hold-out or the final refit (6,469 rows before and after).
The date cannot be rebuilt exactly: the columns that would allow it (`days_since_previous_purchase`, `customer_tenure_days`, the history) are missing too. `clean_data` now also drops, and counts in the cleaning report, any training row that has features but no date (none today), because the folds and the hold-out are built on the date.

## A8: config keys

A recording config was run through the main code paths (`reports/experiments/config_usage.py`): every key is read by some command. The only one that is unused in the default setup is `test_set.random_state`, read only when `cv.temporal` is false (shuffled stratified folds, useful for comparing against the temporal folds);
kept and commented. No key was removed.

## What a retrain with all the fixes gives (temporary run in `reports/_work/final/`, deployed models untouched)

| | Deployed before the round (saved models) | After A1 + A2 + A3 (retrained in a temporary folder) |
|---|---|---|
| Classifier chosen by `auto` | random forest | logistic regression (CV F1 0.7516 ± 0.0195 vs 0.7528 ± 0.0209) |
| Threshold (out-of-fold) | 0.5533 | 0.3576 |
| Hold-out F1 / ROC-AUC | 0.7912 / 0.8011 | 0.7834 / 0.7957 |
| Regressor chosen by `auto` | linear regression | ridge with the unified settings (CV RMSE 2,061 ± 229) — **superseded by H1**: with the regressor's own settings `auto` picks linear regression again (CV RMSE 2,130 ± 241, hold-out 2,320 / 1,224 / 0.499) |
| Hold-out RMSE / MAE / R² | 2,320 / 1,224 / 0.499 | 2,327 / 1,241 / 0.496 (unified run); 2,320 / 1,224 / 0.499 after H1 |

So the net effect on the hold-out is a classifier F1 about 0.008 lower (inside the noise of a 1,298-row hold-out, and CV F1 is the same) with a simpler model, and an unchanged regressor (the ridge, which the unified preprocessing lets win, matches the old linear regression on the hold-out and beats it in CV).
The retrained bundles also carry the new blocks: conformal quantiles and revenue-simulation inputs (regressor), drift reference and calibrator (classifier). **Retrain once with `python main.py --retrain`, then run `python main.py evaluate`, `explain` and `calibration` to refresh the reports**; until then the saved models predate the changed inputs
(the dashboard, the client and `predict` need the retrained models, and the tests that use the saved models skip themselves).
