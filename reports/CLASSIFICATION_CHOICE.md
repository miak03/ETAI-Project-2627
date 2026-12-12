*Historical (21 Nov 2026, random-forest era); the current model choice is in README and reports/ENSEMBLE_CHECK.md / FIXES_ROUND.md.*

# Classification: choosing the final model by F1

Tuning (Optuna, 30 trials) optimises CV ROC-AUC for every model. The final model is chosen by CV F1 at the
model's own out-of-fold F1-optimal threshold (`selection.metric: f1`, rule `one_se`). All numbers below are
from the same date-gap folds (5 folds, 98-day gap) and seeds, all five classifiers tuned, measured once with
`customer_weighting` true and once with false. Mean ± std over the 5 folds ("last 2 folds" = the two most
recent folds, 2 values: report only, never used to choose). Hold-out = the latest 20% of the training rows,
scored at the threshold from the out-of-fold predictions; also never used to choose.

The tables were produced with a `python main.py experiment` command that has since been removed (it is in the git history).

## Tables
### customer_weighting = true

| model | CV ROC-AUC | CV F1 | last 2 folds ROC-AUC | last 2 folds F1 | threshold | hold-out ROC-AUC | hold-out F1 |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.7884 ± 0.0172 | 0.7462 ± 0.0249 | 0.8018 ± 0.0016 | 0.7360 ± 0.0286 | 0.5163 | 0.7959 | 0.7866 |
| random_forest | 0.7870 ± 0.0173 | 0.7522 ± 0.0143 | 0.8016 ± 0.0011 | 0.7481 ± 0.0158 | 0.5877 | 0.7998 | 0.7845 |
| hist_gradient_boosting | 0.7857 ± 0.0160 | 0.7532 ± 0.0152 | 0.8003 ± 0.0010 | 0.7460 ± 0.0198 | 0.3859 | 0.8074 | 0.7973 |
| xgboost | 0.7832 ± 0.0197 | 0.7562 ± 0.0123 | 0.8030 ± 0.0020 | 0.7516 ± 0.0158 | 0.3817 | 0.8088 | 0.7990 |
| lightgbm | 0.7823 ± 0.0206 | 0.7538 ± 0.0145 | 0.8022 ± 0.0055 | 0.7468 ± 0.0157 | 0.3545 | 0.8059 | 0.7872 |

No-model floor (always predict 1): CV F1 0.7104 ± 0.0303 (last 2 folds 0.6893 ± 0.0350), hold-out F1 0.7525

### customer_weighting = false

| model | CV ROC-AUC | CV F1 | last 2 folds ROC-AUC | last 2 folds F1 | threshold | hold-out ROC-AUC | hold-out F1 |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.7875 ± 0.0222 | 0.7484 ± 0.0125 | 0.8031 ± 0.0087 | 0.7424 ± 0.0041 | 0.4293 | 0.7938 | 0.7636 |
| random_forest | 0.7889 ± 0.0154 | 0.7502 ± 0.0091 | 0.8009 ± 0.0043 | 0.7487 ± 0.0141 | 0.4512 | 0.8108 | 0.7820 |
| hist_gradient_boosting | 0.7868 ± 0.0174 | 0.7520 ± 0.0156 | 0.7957 ± 0.0094 | 0.7436 ± 0.0002 | 0.4713 | 0.8107 | 0.7734 |
| xgboost | 0.7851 ± 0.0176 | 0.7515 ± 0.0106 | 0.7966 ± 0.0126 | 0.7426 ± 0.0070 | 0.4817 | 0.8150 | 0.7827 |
| lightgbm | 0.7834 ± 0.0217 | 0.7499 ± 0.0125 | 0.7973 ± 0.0148 | 0.7393 ± 0.0048 | 0.4184 | 0.8189 | 0.7936 |

No-model floor (always predict 1): CV F1 0.7104 ± 0.0303 (last 2 folds 0.6893 ± 0.0350), hold-out F1 0.7525

### Model chosen by the one_se rule

| customer_weighting | selection.metric | chosen | why |
|---|---|---|---|
| true | roc_auc | **logistic_regression** (hold-out F1 0.7866) | cut-off 0.7807; best logistic_regression 0.7884 |
| true | f1 | **random_forest** (hold-out F1 0.7845) | cut-off 0.7507; best xgboost 0.7562 |
| false | roc_auc | **logistic_regression** (hold-out F1 0.7636) | cut-off 0.7820; best random_forest 0.7889 |
| false | f1 | **logistic_regression** (hold-out F1 0.7636) | cut-off 0.7450; best hist_gradient_boosting 0.7520 |

The unweighted/weighted ROC-AUC of logistic regression (0.7884 weighted) matches the earlier README figure,
and the run `python main.py --retrain` reproduced the weighted table exactly (same chosen model, same CV scores).

## Reading the tables

- **Floor.** Always predicting 1 gives CV F1 0.710 and hold-out F1 0.753 (ROC-AUC 0.5). The best models are about
  0.04 F1 above the floor in CV; on the hold-out, the weaker configurations (unweighted logistic regression 0.764,
  weighted random forest 0.785) are only 0.01 to 0.03 above it, so F1 differences between models are small compared
  with the floor and with the fold std (0.01 to 0.025).
- **Metric used to choose.** With ROC-AUC, logistic regression is chosen in both settings (it has the best or
  near-best ROC-AUC and is the simplest). With F1 and weighting, logistic regression drops out: its CV F1 is the
  lowest (0.7462 ± 0.0249, below the cut-off 0.7507), because it has the most unstable F1 across folds. The boosted
  models and the random forest are statistically indistinguishable on CV F1, so `one_se` takes the simplest of
  them, random forest. Without weighting every model is inside the cut-off, so logistic regression is kept.
- **Weighting vs no weighting, CV only.** CV ROC-AUC is the same (differences <= 0.003, mixed sign). CV F1 is
  higher with weighting for 4 of 5 models (xgboost +0.005, lightgbm +0.004, random forest +0.002, hist. gradient
  boosting +0.001; logistic regression -0.002) and so is the best single CV F1 (weighted xgboost 0.7562 vs
  unweighted hist. gradient boosting 0.7520). On the last 2 folds weighting gives the higher F1 for 3 of 5 models
  (xgboost, lightgbm, hist. gradient boosting). All of these gaps are far inside one std, so the evidence is weak but consistently on one side.

## Recommendation: `customer_weighting: true`

Keep it on. On CV (the only thing used for the decision) it is neutral on ROC-AUC and equal or better on F1 for
4 of 5 models and for the best model; it also makes every customer count equally, which is what the
customer-weighted scores in the run reports measure (earlier result: customer-weighted ROC-AUC 0.663 -> 0.704 for
the best model). The hold-out is mixed (it favours weighting for 4 of 5 models, all but lightgbm) and was not used.

`config.yaml` already has `training.customer_weighting: true`, so no value changed.

## Result of `python main.py --retrain` (weighting true, selection.metric f1, one_se)

- Chosen classifier: **random_forest** (CV F1 0.7522 ± 0.0143, threshold 0.5877), hold-out F1 **0.7845**
  (ROC-AUC 0.7998). Regressor: linear regression (unchanged).
- Submission file: `results/ATI_Group_17_Version12.csv` (not submitted).

## Two configurations worth one Kaggle submission each

1. **The recommended one: weighting true, selection.metric f1, one_se -> random forest** (the file above). It is the
   pipeline's own answer.
2. **Weighting true, the best CV F1 model: xgboost** (CV F1 0.7562, best on the last 2 folds too (0.7516), hold-out
   F1 0.7990; threshold 0.3817). Reproduce it with `selection.rule: best` (or pin `model: xgboost`). It tests whether
   the one-standard-error preference for the simpler model costs F1 on the Kaggle test period.

(The earlier deployed choice, weighted logistic regression, hold-out F1 0.7866, is the natural third reference if
it has not been submitted yet.)
