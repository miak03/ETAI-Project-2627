*Historical: ran against commit 273fd83; the ensemble option was removed from the pipeline afterwards (tested, not adopted).*

# Ensemble or single model? A fair check

*Earlier round: where this report says "deployed" classifier it means the random forest of that time; the final classifier is the logistic regression (see the README).*

Reproduce: `python reports/experiments/ensemble_check.py run single`, `... run ensemble`, `... analyse` (output: `reports/experiments/ensemble_check_output.txt`) and
`python reports/experiments/ensemble_shap_feasibility.py` (output: `reports/experiments/ensemble_shap_feasibility_output.txt`).
Both runs call the real `train` function with temporary configs (outputs in `reports/_work/`, git-ignored); `config.yaml`, `models/`, `results/ATI_Group_17_Version14.csv` and
`results/spend_predictions.csv` were not touched. Same data, same date-gap folds, same seeds, same tuning budget (30 Optuna trials per model), `feature_selection.min_votes: 1`.

## What an ensemble is, and the one rule that keeps the comparison fair

An ensemble here is the plain average of the probabilities of four models (logistic regression, random forest, histogram gradient boosting, XGBoost), each tuned on its own, the three tree models with ordinal encoding of the categories.
Like a panel of four advisers instead of one: their individual mistakes partly cancel.

The F1 score needs a cut-off (the threshold above which we say "returns"). **The threshold must be chosen without the hold-out**, otherwise the hold-out stops being an independent exam: it would have helped choose the answer it then grades.
Miguel's notebook pooled the out-of-fold and hold-out probabilities to set the threshold (`pool_holdout_threshold: true`). Here **both sides use a threshold taken only from out-of-fold probabilities of the training part**
(the single model as `train` always does; the ensemble with `pool_holdout_threshold: false`). The pooled number is shown once, for reference only.

## Results

**Step 1, the single model today (`model: "auto"`, one-standard-error rule on CV F1): random forest.** With `min_votes: 1` nothing changed at the top: the tuning already picked `min_votes` 1 in the earlier runs, and the same model wins.

| Candidate | CV F1 | CV ROC-AUC | Threshold (out-of-fold) | Hold-out F1 | Hold-out ROC-AUC |
|---|---|---|---|---|---|
| logistic regression | 0.7493 ± 0.0247 | 0.7880 ± 0.0186 | 0.5037 | 0.7932 | 0.7987 |
| **random forest (chosen)** | **0.7528 ± 0.0209** | 0.7861 ± 0.0177 | 0.5533 | 0.7912 | 0.8011 |
| hist. gradient boosting | 0.7502 ± 0.0236 | 0.7834 ± 0.0163 | 0.3284 | 0.7968 | 0.8087 |
| xgboost (best CV F1) | 0.7567 ± 0.0146 | 0.7845 ± 0.0139 | 0.3848 | 0.7956 | 0.8058 |
| lightgbm | 0.7501 ± 0.0220 | 0.7821 ± 0.0159 | 0.2777 | 0.7879 | 0.8038 |

The rule takes the simplest model within one standard error (0.0065) of the best CV F1 (xgboost, 0.7567): the cut-off is 0.7501, and the random forest is the simplest model above it.

**Step 2 and 3, single winner vs ensemble** (mean ± std over the 5 date-gap folds; thresholds from out-of-fold probabilities only):

| | CV F1 | CV ROC-AUC | Threshold | Hold-out F1 | Hold-out ROC-AUC |
|---|---|---|---|---|---|
| Single: random forest | 0.7528 ± 0.0209 | 0.7861 ± 0.0177 | 0.5533 | 0.7912 | 0.8011 |
| Ensemble (mean of 4) | **0.7551 ± 0.0222** | **0.7948 ± 0.0179** | 0.4534 | **0.8005** | **0.8081** |
| *Reference only, optimistic:* ensemble with the threshold pooled with the hold-out (0.4662) | | | | *0.8057* | |

**The 0.8057 is optimistic**: the hold-out helped choose that threshold. It is 0.005 higher than the fair 0.8005, which is roughly what choosing the threshold on the exam costs in honesty.
Per member inside the ensemble run: logistic regression 0.7493 (CV F1), random forest 0.7526, histogram gradient boosting 0.7513, XGBoost 0.7579; so the average (0.7551) is not above its best member on F1, but it is above all of them on ROC-AUC (0.7948 vs 0.7903 for XGBoost).
Ordinal encoding is not what helps (the three tree members score the same as their target-encoded versions in the single run); the gain, where there is one, comes from averaging.

### Paired comparison per fold (ensemble minus single winner, same folds)

| Metric | Difference per fold | Mean | Std of the difference | Ensemble better in | p, paired t-test | p, corrected paired t-test (Nadeau-Bengio) |
|---|---|---|---|---|---|---|
| CV F1 | +0.0006, +0.0006, +0.0055, +0.0100, -0.0053 | **+0.0023** | 0.0058 | 4 of 5 folds | **0.42** | 0.66 |
| CV ROC-AUC | +0.0151, +0.0130, +0.0072, +0.0085, -0.0003 | +0.0087 | 0.0059 | 4 of 5 folds | 0.031 | 0.16 |

The F1 difference is a quarter of a standard deviation of the fold-to-fold noise: not distinguishable from zero. The ROC-AUC difference is consistent in direction (4 of 5 folds) and passes the plain test but not the corrected one, which allows for the overlap between folds (five folds are not five independent samples).

### Hold-out, each model at its own out-of-fold threshold (1,298 purchases, 783 real returners)

| | F1 | Precision | Recall | Predicted returners | ROC-AUC | Customer-weighted ROC-AUC | ROC-AUC without the 10 biggest customers |
|---|---|---|---|---|---|---|---|
| Single: random forest | 0.7912 | 0.7088 | 0.8953 | 989 | 0.8011 | 0.7650 | 0.7463 |
| Ensemble | 0.8005 | 0.7387 | 0.8736 | 926 | 0.8081 | 0.7831 | 0.7537 |

The ensemble is ahead on the hold-out in every number (F1 +0.009, weighted ROC-AUC +0.018) and is more precise with a little less recall (it says "returns" for 63 fewer purchases). A paired bootstrap over the hold-out purchases puts the F1 gap at +0.0093 with a 95% interval of [-0.0008, +0.0195] (the ensemble is better in 96% of the resamples; rows of the same customer are not independent, so this is
if anything too optimistic): the same direction as the CV, borderline on its own, and not what the decision rule asks for.

### Kaggle test rows if we switched
Single random forest: 786 predicted returners; ensemble: 763. **41 of 986 rows (4.2%) change class**: 32 go from "returns" to "does not return", 9 the other way. The mean difference of the probabilities is 0.084.
(Predictions generated into `reports/_work/`, not `results/`.)

## Cost

- **Training time** (whole `train` classification run on this machine, tuning included): single model, 5 candidates tuned + refit: **5.9 min**; ensemble, 4 members tuned + refit: **4.4 min**. The four members cost 4.2 min, the same as the same four candidates in the single run
  (0.9 + 0.9 + 1.9 + 0.5 min), so the ensemble adds no extra training; the single run is longer only because it also tunes LightGBM.
- **Explaining the ensemble by averaging the members' SHAP values on the probability scale** (prototype, not implemented in `explain`, client or dashboard): **feasible**. Tested on 20 hold-out rows, the members fitted on the training part, background 200 training rows:

| Member | Explainer giving probability-scale SHAP values | Time, 20 rows | Max additivity error (base + sum = member probability) |
|---|---|---|---|
| XGBoost | `TreeExplainer`, interventional, `model_output="probability"` (exact tree SHAP; uses 100 of the background rows, its limit) | 0.02 s | 7e-8 |
| Random forest | `TreeExplainer`, interventional (the forest's output already is the probability) | 1.1 s | 8e-6 |
| Logistic regression | `PermutationExplainer` on `predict_proba` (the linear explainer is on the log-odds scale) | 0.3 s | 8e-11 |
| Hist. gradient boosting | `PermutationExplainer` on `predict_proba` (no tree explainer for scikit-learn's model) | 2.0 s | 6e-4 |

  Averaged by original column (a feature a member does not use counts as 0; the base values averaged), **mean base + sum of the averaged SHAP values reproduces the ensemble probability with a maximum error of 1.4e-4 over the 20 rows** (mean 1.4e-5): additivity holds.
  The permutation explainer is additive by construction but estimates the Shapley values by sampling (1,000 evaluations per row, a few permutations), so the logistic regression and the gradient boosting attributions carry sampling noise that the tree explainers do not.
  A faster alternative for logistic regression (rescale the log-odds SHAP values to the probability scale) is also additive but distributes the credit very differently (top feature 0.126 instead of 0.069 on average), so it was not used.
- **Time for `explain`:** about 3.5 s for the four members on 20 rows, i.e. about **2.9 min for the 986 test rows** (RF 56 s, HGB 99 s, LR 16 s, XGBoost 1 s) plus about 3.8 min for the 1,298 hold-out rows of the refit models, against roughly 2 min for the random forest alone today;
  one customer in the client takes under 0.5 s. It needs new code (one explainer per member type, merging by column, four fitted pipelines in the explanation) and the explain, client and dashboard parts that read "one model" would have to change.

## Decision: KEEP the single model (random forest); the ensemble is "tested, not adopted"

The rule: adopt the ensemble if its CV F1 is better than the single winner with a paired p < 0.05 **and** its hold-out F1 (out-of-fold threshold) is not lower.
The hold-out condition is met (0.8005 vs 0.7912), but the CV F1 condition is not: the ensemble is better by 0.0023 F1 with **p = 0.42** (corrected 0.66). The difference is inside the noise, so the one-standard-error principle applies: when the data cannot tell two models apart, keep the simpler one.
The ensemble does look slightly better on ROC-AUC, in 4 of 5 folds and on the hold-out (and on the customer-weighted ROC-AUC), and it would change 41 Kaggle predictions, but it needs four tuned models, new explanation code and a slower `explain`, and F1 is the metric that decides.

For the report: *"Averaging four tuned models raised the cross-validated ROC-AUC from 0.786 to 0.795 and the hold-out F1 from 0.791 to 0.801, but the cross-validated F1 gain (+0.002) was not statistically distinguishable from zero (paired p = 0.42), and the ensemble would be harder to explain; we therefore kept the single random forest."*
The configuration comment in `config.yaml` that says the ensemble beat the single model refers to the logistic regression that `auto` picked at the time; against today's random forest the gap is no longer significant (that comment was not changed).

## Re-test with 10 shorter folds (review round, after the model fixes)

Same rule fixed in advance (adopt only if the CV F1 is better with a paired p < 0.05 **and** the hold-out F1 with the out-of-fold threshold is not lower), same 98-day gap, but **10 date-gap folds instead of 5** (shorter folds, more evidence for the paired test), run with the config after the review fixes
(`document_series` dropped, one preprocessing block, no class weights, `min_votes` tuned): `python reports/experiments/ensemble_check.py run single10`, `run ensemble10`, `analyse single10 ensemble10` (output: `reports/experiments/ensemble_check_10folds_output.txt`).
Without class weights the single model that `auto` picks is now the **logistic regression** (not the random forest); the thresholds of both sides come from out-of-fold probabilities only.

| | CV F1 | CV ROC-AUC | Threshold | Hold-out F1 | Hold-out ROC-AUC | Customer-weighted ROC-AUC | Precision / recall |
|---|---|---|---|---|---|---|---|
| Single: logistic regression | 0.7412 ± 0.0484 | 0.7768 ± 0.0493 | 0.3708 | 0.7800 | 0.7959 | 0.7768 | 0.756 / 0.806 |
| Ensemble (mean of 4) | 0.7460 ± 0.0493 | 0.7816 ± 0.0469 | 0.3683 | 0.7942 | 0.8075 | 0.7844 | 0.759 / 0.833 |
| *Reference only, optimistic:* ensemble with the hold-out pooled into the threshold (0.3603) | | | | *0.7973* | | | |

(The single candidates under the 10 folds, CV F1: random forest 0.7458, LightGBM 0.7427, XGBoost 0.7415, logistic regression 0.7412, histogram gradient boosting 0.7382: all inside one standard error, so the simplest, logistic regression, wins.)

| Paired comparison, ensemble - single | Difference per fold | Mean | Sd | Better in | p, paired t | p, corrected |
|---|---|---|---|---|---|---|
| CV F1 | +0.0044, +0.0100, +0.0078, +0.0049, +0.0141, +0.0236, -0.0022, +0.0056, -0.0242, +0.0034 | +0.0047 | 0.0123 | 8 of 10 folds | **0.25** | 0.59 |
| CV ROC-AUC | -0.0015, +0.0082, +0.0123, +0.0033, -0.0023, +0.0123, +0.0016, -0.0027, -0.0053, +0.0220 | +0.0048 | 0.0087 | 6 of 10 folds | 0.12 | 0.44 |

On the hold-out the ensemble is ahead (F1 +0.0142, paired bootstrap 95% interval [+0.002, +0.026]), and 64 of 986 Kaggle rows would change class (16 "returns" to "does not", 48 the other way; 730 vs 698 predicted returners). Training took 8.1 min (ensemble) vs 11.5 min (five single candidates).

**Result: the same decision.** More folds raised the power a little (the CV F1 p-value went from 0.42 to 0.25, the ensemble is better in 8 of 10 folds) but the F1 difference (+0.005) is still about a third of its fold-to-fold spread, so the rule is not met: **the ensemble is not adopted**; `model: "auto"` stays.
`ensemble.pool_holdout_threshold` is now `false` in the config (the hold-out must not help choose the threshold) and the comment above the `ensemble` block describes both comparisons.
