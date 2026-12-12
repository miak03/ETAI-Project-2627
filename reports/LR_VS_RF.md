# Logistic regression or random forest?

**Answer: keep logistic regression.** The random forest is slightly ahead on average, but not by more than chance would give.

## The question

The model choice takes the *simplest* model that is close enough to the best one ("one standard error" rule). Logistic regression is the simpler of the two.

- With the F1 we use today (one threshold, all 5 folds) the rule picks **logistic regression**.
- With the stricter rolling-threshold F1 (each fold uses a threshold from earlier folds only; folds 2-5) it picks the **random forest** (0.7501 against 0.7412, p = 0.15).
- On the latest period kept aside (the hold-out) both score F1 0.7834.

So we collected more evidence.

## The decision rule (fixed before looking at the results)

Switch to the random forest **only if both** hold:

1. on 10 date-gap folds its F1 is better than logistic regression with a paired test p < 0.05, and the normal and the rolling version agree on the direction;
2. its hold-out F1 (threshold chosen without the hold-out) is not lower.

Otherwise keep logistic regression.

## How it was measured

Both models were tuned exactly as `train` tunes them (5 folds, 30 trials, seed 42), and those settings were then reused unchanged for every measurement below.
The 10 folds keep the 98-day gap between training and validation. The paired test is a two-sided paired t-test on the per-fold F1.
Script: `reports/experiments/lr_vs_rf.py`; raw output: `reports/experiments/lr_vs_rf_output.txt`. The saved models and the submitted file were not changed.

## 1. Ten folds

| Fold | LR | RF | RF − LR | LR rolling | RF rolling | RF − LR rolling |
|---|---|---|---|---|---|---|
| 1 | 0.6849 | 0.6934 | +0.0084 | – | – | – |
| 2 | 0.8102 | 0.8207 | +0.0105 | 0.7538 | 0.8188 | +0.0649 |
| 3 | 0.7718 | 0.7757 | +0.0039 | 0.7242 | 0.7787 | +0.0545 |
| 4 | 0.7248 | 0.7269 | +0.0021 | 0.7145 | 0.7219 | +0.0074 |
| 5 | 0.7819 | 0.7619 | -0.0200 | 0.7819 | 0.7596 | -0.0223 |
| 6 | 0.6971 | 0.7286 | +0.0315 | 0.6931 | 0.7273 | +0.0342 |
| 7 | 0.7388 | 0.7538 | +0.0150 | 0.7388 | 0.7352 | -0.0036 |
| 8 | 0.7929 | 0.7664 | -0.0265 | 0.7929 | 0.7652 | -0.0277 |
| 9 | 0.7562 | 0.7343 | -0.0220 | 0.7562 | 0.7320 | -0.0242 |
| 10 | 0.6572 | 0.6920 | +0.0348 | 0.6540 | 0.6920 | +0.0380 |

| | Normal threshold | Rolling threshold |
|---|---|---|
| Logistic regression, mean ± std | 0.7416 ± 0.0502 | 0.7344 ± 0.0436 |
| Random forest, mean ± std | 0.7454 ± 0.0390 | 0.7479 ± 0.0372 |
| RF − LR | +0.0038 | +0.0135 |
| Folds the random forest wins | 7 of 10 | 5 of 9 |
| Paired t-test p | 0.587 | 0.288 |
| Stricter test for overlapping training data (Nadeau-Bengio) p | 0.799 | 0.596 |
| One-standard-error rule picks | logistic regression | random forest |

The two versions agree on the direction (random forest ahead), but neither is anywhere near p < 0.05. The rule still picks a different model in each version; with the rolling F1, logistic regression misses the cut-off by only 0.0011.

Noticed after the fact (not part of the rule): the rolling advantage comes from folds 2 and 3, whose threshold rests on only one or two earlier folds. Over folds 4-10 the average difference is +0.0003.

## 2. Month by month on the hold-out

Both models were fitted once on the data before the hold-out, then scored month by month.

| Month | Purchases | LR | RF | RF − LR |
|---|---|---|---|---|
| 2023-06 | 37 | 0.7925 | 0.8163 | +0.0239 |
| 2023-07 | 87 | 0.6591 | 0.7059 | +0.0468 |
| 2023-08 | 58 | 0.8193 | 0.8049 | -0.0144 |
| 2023-09 | 48 | 0.7887 | 0.7647 | -0.0240 |
| 2023-10 | 76 | 0.7692 | 0.7423 | -0.0270 |
| 2023-11 | 113 | 0.7321 | 0.7387 | +0.0066 |
| 2023-12 | 44 | 0.8308 | 0.8000 | -0.0308 |
| 2024-01 | 55 | 0.8571 | 0.8667 | +0.0095 |
| 2024-02 | 68 | 0.7917 | 0.7835 | -0.0082 |
| 2024-03 | 102 | 0.6731 | 0.6600 | -0.0131 |
| 2024-04 | 40 | 0.7925 | 0.8148 | +0.0224 |
| 2024-05 | 25 | 0.8333 | 0.7647 | -0.0686 |
| 2024-06 | 63 | 0.7179 | 0.7229 | +0.0049 |
| 2024-07 | 85 | 0.7312 | 0.7356 | +0.0044 |
| 2024-08 | 49 | 0.8533 | 0.8219 | -0.0314 |
| 2024-09 | 42 | 0.8710 | 0.8276 | -0.0434 |
| 2024-10 | 69 | 0.8081 | 0.8235 | +0.0154 |
| 2024-11 | 87 | 0.8205 | 0.8642 | +0.0437 |
| 2024-12 | 72 | 0.7912 | 0.8211 | +0.0298 |
| 2025-01 | 48 | 0.8125 | 0.8529 | +0.0404 |
| 2025-02 | 30 | 0.8947 | 0.8108 | -0.0839 |

Over 21 months the random forest wins 11 and logistic regression 10. The average difference is −0.0046 (p = 0.56). Months with few purchases jump around a lot.

## 3. Resampling the hold-out customers

The hold-out has 241 customers (1,298 purchases). We drew customers with replacement 2,000 times, keeping all purchases of each drawn customer together.

| | RF − LR in F1 |
|---|---|
| On the hold-out as it is | +0.00006 |
| Average over the resamples | −0.0000 |
| 95% interval | −0.0172 to +0.0157 |
| Resamples where the random forest is higher | 50% |

A coin toss: the hold-out cannot tell the two apart.

## 4. Is the random forest stable?

Same settings, only the random seed of the forest changed.

| Forest seed | 10-fold F1 | 10-fold rolling F1 | Hold-out F1 |
|---|---|---|---|
| 0 | 0.7453 | 0.7488 | 0.7912 |
| 1 | 0.7447 | 0.7463 | 0.7889 |
| 2 | 0.7453 | 0.7485 | 0.7851 |
| 42 (used in the project) | 0.7454 | 0.7479 | 0.7834 |
| *Logistic regression* | *0.7416* | *0.7344* | *0.7834* |

The cross-validation edge is small but stable: every seed is ahead (+0.003 to +0.004 normal, +0.012 to +0.014 rolling). On the hold-out the seed alone moves the random forest by 0.008, which is as large as the differences we are trying to judge.

## Decision

| Condition | Result | Met? |
|---|---|---|
| 10-fold F1 better with p < 0.05, both versions agreeing on the direction | ahead in both, p = 0.59 and 0.29 | **no** |
| Hold-out F1 not lower | 0.78342 against 0.78335 | yes |

**The first condition fails, so logistic regression stays.** This does not show that the two models are equally good, only that our data cannot separate them. With no clear gain, we keep the simpler model.

## A Kaggle candidate, for information only

`results/ATI_Group_17_RF_candidate.csv` holds the random forest's predictions (threshold 0.4222). It differs from the submitted `Version15` in 89 of 986 rows (43 change from "returns" to "does not return", 46 the other way), and predicts 713 returners against 710.

**Its Kaggle public score is not the decision criterion.** The public score is computed on only part of the test rows. With 89 rows that differ, a few lucky or unlucky ones can move it either way, so it says little about which model is better.
