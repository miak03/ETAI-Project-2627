# The regressor predicts too little: cause, four corrections, decision

*Earlier round: where this report says "deployed" classifier it means the random forest of that time; the final classifier is the logistic regression (see the README).*

Reproduce: `python reports/experiments/regressor_bias.py` (tunes the five regressors twice, about 10 minutes; full output in `reports/experiments/regressor_bias_output.txt`).
Every correction factor is estimated **only on out-of-fold predictions of the date-gap CV folds** (training part); the hold-out is used only to report. Each CV fold is scored with a factor
estimated on the *other* folds, so no fold corrects itself. Every correction is applied to **every** regression candidate during model selection.
Nothing deployed was changed: `models/`, `results/ATI_Group_17_Version14.csv` and `results/spend_predictions.csv` are untouched.

## 1. Verified: the target is transformed

`regression.log_target: true`: the regressor is trained on `log1p(spend)` and its prediction is back-transformed with `expm1` (an older in-pipeline smearing switch, `regression.smearing`, was off and has since been removed: `regression.bias_correction: smearing` is the same method, estimated on out-of-fold predictions).
So the hypothesis' premise holds.

## 2. The problem in simple words

A model trained on the logarithm of the spend learns the *typical* customer like this one (about the median spend). The *average* spend is higher than the typical one because a few
big spenders pull it up. Add up the typical spend of every customer and you get less than the real total. On returners the regressor predicts 71-72% of the real mean (CV 1,433 vs 1,991 EUR; hold-out 1,560 vs 2,199 EUR).

There is a second cause, shown by the raw-spend version below: **spending grows over time**. The mean real spend of returners in the validation part is 13% to 70% above the training part in every CV fold (+70%, +35%, +13%, +26%, +17%), and the
hold-out is +19% above the whole training part (2,199 vs 1,843 EUR). A model trained on the past predicts low for a later period even when it is unbiased on the past.

## 3. The four versions

(a) none (current): `expm1` of the prediction. (b) Duan smearing: `exp(prediction) x mean(exp(residual)) - 1`. (c) ratio: `expm1(prediction) x sum(real) / sum(predicted)`. (d) every candidate trained on the raw spend (no log).
Factors: (b) 2.02 (random forest) / 1.98 (linear), (c) 1.83 (random forest) / 1.39 (linear).

**Model chosen by the one-standard-error rule under each version:** (a) linear regression, (b) **random forest**, (c) **random forest**, (d) linear regression. Under (b) and (c) the rule picks a different regressor: the correction wrecks the
linear model (its log-scale residuals are large), and the forest is then the only candidate within one standard error of the best.

### Regression only, chosen model of each version

| Version (model) | CV RMSE (EUR) | CV MAE | CV R² | CV mean predicted / real | Hold-out RMSE | Hold-out MAE | Hold-out R² | Hold-out mean predicted / real |
|---|---|---|---|---|---|---|---|---|
| (a) none (linear regression) | 2,126.6 ± 246.8 | 1,305.7 ± 128.0 | 0.179 ± 0.320 | 72% | **2,320.3** | **1,224.0** | **0.499** | 71% |
| (b) smearing (random forest) | 2,110.2 ± 42.2 | 1,441.0 ± 109.7 | 0.221 ± 0.144 | 112% | 2,878.4 | 1,627.6 | 0.229 | 125% |
| (c) ratio (random forest) | 2,045.7 ± 80.0 | 1,358.7 ± 67.8 | 0.261 ± 0.180 | 101% | 2,726.9 | 1,498.5 | 0.308 | 113% |
| (d) raw-spend target (linear regression) | **1,956.5 ± 199.0** | 1,268.7 ± 93.2 | 0.315 ± 0.228 | 87% | 2,454.5 | 1,263.6 | 0.439 | 89% |

### The same model (linear regression) under each version

| Version | CV RMSE | Hold-out RMSE | Hold-out mean predicted / real | Combined RMSE | Combined total revenue vs real | Version 2 revenue vs real |
|---|---|---|---|---|---|---|
| (a) none | 2,126.6 | 2,320.3 | 71% | 1,972 | **-12.3%** | -27.6% |
| (b) smearing | 3,259.8 | 3,174.2 | 141% | 2,903 | +73.7% | +43.4% |
| (c) ratio | 2,383.7 | 2,346.6 | 99% | 2,138 | +21.8% | **+0.6%** |
| (d) raw spend | 1,956.5 | 2,454.5 | 89% | 2,063 | +14.4% | -7.9% |

### Deciles of real spend (hold-out returners): mean predicted / mean real

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 (top 10%) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) none | 719% | 306% | 146% | 97% | 88% | 71% | 56% | 65% | 63% | **62%** |
| (b) smearing (RF) | 1371% | 619% | 302% | 209% | 199% | 148% | 124% | 110% | 111% | 92% |
| (c) ratio (RF) | 1240% | 561% | 273% | 189% | 180% | 134% | 113% | 100% | 101% | 83% |
| (d) raw spend | 1132% | 449% | 224% | 154% | 159% | 123% | 98% | 87% | 80% | 55% |

The corrections lift the high deciles but push the small spenders (deciles 1-5) up even more: a single factor cannot fix a model whose error depends on the size of the spend. Sorting by the real spend exaggerates both ends (see `EXPECTED_SPEND.md`).

### The combined official output (spend if predicted to return, else 0), locked hold-out, deployed classifier, chosen model of each version

| Version (model) | RMSE | MAE | Total predicted | Total real | Revenue error |
|---|---|---|---|---|---|
| (a) none (linear) | **1,972** | **974** | 1,341,903 | 1,530,622 | **-12.3%** |
| (b) smearing (random forest) | 2,502 | 1,393 | 2,407,701 | 1,530,622 | +57.3% |
| (c) ratio (random forest) | 2,342 | 1,278 | 2,179,303 | 1,530,622 | +42.4% |
| (d) raw spend (linear) | 2,063 | 1,078 | 1,751,138 | 1,530,622 | +14.4% |

### Paired comparison of the per-fold CV RMSE against (a)

| Comparison | Difference per fold (version - (a)) | Mean | p, plain paired t | p, corrected paired t (Nadeau-Bengio) |
|---|---|---|---|---|
| chosen models: (b) random forest vs (a) linear | -290, -199, +55, -23, +376 | -16 | 0.89 | 0.94 |
| chosen models: (c) random forest vs (a) linear | -249, -246, -11, -78, +179 | -81 | 0.37 | 0.62 |
| chosen models: (d) linear vs (a) linear | -214, -314, -141, -81, -101 | **-170** | **0.016** | 0.10 |
| same model: (b) linear vs (a) linear | +14, +927, +1578, +1270, +1878 | **+1,133 (worse)** | 0.024 | 0.14 |
| same model: (c) linear vs (a) linear | -36, +198, +420, +226, +477 | **+257 (worse)** | 0.048 | 0.21 |

Only the raw-spend version improves the CV RMSE consistently (all five folds, plain p = 0.016, corrected p = 0.10). A correction applied to the *same linear model* makes the RMSE significantly worse (plain test); applied together with the forest it is not worse.

## 4. Decision: keep (a), no correction (`regression.bias_correction: none`)

The rule: adopt the version whose combined hold-out total revenue is closest to the real one, unless its CV RMSE is significantly worse than (a) (p < 0.05); if none qualifies, keep (a).
The combined revenue error is -12.3% for (a) and +14.4%, +42.4%, +57.3% for (d), (c), (b), so **no version is closer to the real total than (a)**: (a) stays.

**Why the correction does not help the total, in simple words:** the total revenue is currently "only" 12.3% low because two mistakes cancel. The regressor predicts too little for every returner (about -29%), but the classifier
says "returns" for 907 hold-out customers while only 694 really returned (the F1-optimal threshold favours recall), and every one of those false alarms adds a predicted spend to the total. Raising the regressor alone removes the
first mistake but keeps the second, and the total overshoots (+14% to +74%). The first mistake is real (the regressor really is low), but the official total looks better than it deserves.

## 5. What was implemented anyway (default off)

- `regression.bias_correction: none | smearing | ratio` (and the existing `regression.log_target: false` for the raw-spend version). The factor is estimated on the out-of-fold predictions, scored fold by fold on the other folds,
  applied to every candidate during model selection, **stored in the saved regressor bundle** (`bias_correction`, `bias_factor`) and applied in `predict`, the client, the dashboard and `evaluate`. The config hash ignores the key (so the classifier is not
  flagged stale) and `python main.py` retrains when the regressor's stored method differs from the config. A test (`tests/test_bias_correction.py`) checks that the factor is stored and applied at prediction.
- Because the default stays `none`, the regressor was **not retrained**, the Kaggle file, `spend_predictions.csv` and the SHAP plots are unchanged (a constant factor would not change the SHAP plots either; only the EUR figure in their titles).

## 6. For the team to decide (not done)

- **A revenue forecast that is right in total** would need the regressor correction *and* a probability that is right on average: with the ratio-corrected linear regression, version 2 (calibrated probability x predicted spend) gives a total of **+0.6%** against the real revenue
  (RMSE 1,949 EUR, vs 1,937 EUR for version 2 without correction and -27.6% revenue). The per-customer official output (version 1) stays as it is.
- The spend grows over time (+19% in the hold-out), so any correction fitted on the past is a gamble on the future: factors estimated on **earlier folds only** make the RMSE much worse (linear regression, folds 2-5: 2,075 EUR with no correction, 2,962 with the ratio, 4,351 with smearing),
  because the bias is not constant across periods.
- Option (d) (train on the raw spend) improves the CV RMSE (-170 EUR, plain p = 0.016) but not the hold-out (RMSE 2,455 vs 2,320) or the hold-out revenue; with only 5 folds and a drifting spend it is not enough evidence to switch.
