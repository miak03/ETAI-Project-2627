# Walk-forward retraining (week 12, section 3)

Reproduce: `python reports/experiments/label_reconstruction.py`, `python reports/experiments/walk_forward_eval.py`, `python reports/experiments/walk_forward_context.py`
(outputs saved next to the scripts in `reports/experiments/`). The code is in `src/walk_forward.py`; the Kaggle candidate is behind a switch that is **off** (see section 5).
`config.yaml` defaults, `models/`, `results/ATI_Group_17_Version14.csv` and `results/spend_predictions.csv` were not changed.

## 1. Why retraining matters, and the rule we must respect

A model trained once is frozen before the Kaggle period starts (the test set covers 2025-05-24 to 2026-10-06, about 16 months, starting 98 days after the training data ends). In production a shop retrains as time goes on, with every
purchase whose 90-day outcome is already known. If customers' behaviour or spending drifts (our returners spend 19% more in the hold-out than in the training part), a model that keeps learning should keep up.

The rule: **a row is only ever predicted by a model trained on rows at least 98 days older than the row's own retrain date** (`cv.gap_days`). At a retrain date *s* the model uses the rows dated on or before *s* - 98 days; their 90-day windows end
8 days before *s* at the latest, so their labels are known at *s*. It then predicts the rows dated from *s* until the next retrain date. Nothing dated on or after *s* is used for those rows.

## 2. Can the labels be rebuilt from the purchases alone? (decides whether the Kaggle walk-forward can be built)

**Labels: yes, 99.75% agreement.** On train.csv, `repeat_purchase_90d` rebuilt as "the same customer has a later purchase within 90 days" agrees with the real label for 6,267 of the 6,283 rows whose 90-day window ends before the last date in the file (2025-02-15):

| | rebuilt 0 | rebuilt 1 |
|---|---|---|
| real 0 | 2,772 | 0 |
| real 1 | 16 | 3,495 |

No false positives. The 16 misses are real returners whose next purchase *in the file* is 91 to 519 days later (they spent money in the next 90 days, so the purchase exists but is missing from the file; 0.25% of the rows). The three readings of "later" (a later day, a later
timestamp, the same day) give the same result, and so does dropping the 10 duplicate rows. This is above the 97% bar, so step 4 was built.

**Spend: yes, with `Total a Pagar`.** Summing the purchase-amount column over the customer's later purchases within 90 days reproduces `spend_next_90d` **exactly for 97.45%** of the 3,369 returners with a known spend and a complete window (within 1 EUR: the same 97.45%, so the rest are real gaps, not rounding).
`Total Liquido` matches 2.0% of the rows and `Total Bruto` 0.06%. (142 returners with a complete window have no spend value in the data.)

**How complete is the history in the files?** For the test rows the previous purchase is in the files for 100% of the rows with a known `days_since_previous_purchase`, and the gap to it equals that column for **89.7%** (train.csv: 98.8%). The other 96 test rows (10.3%) have a purchase between the one in the files and the row:
81% of them are in the first four months of the test period, i.e. the purchase fell into the 98-day hole between the end of train.csv and the start of test.csv, which neither file contains. For the same reason the files show fewer earlier purchases than `prior_purchase_count` for most test rows (median 26 visible vs 28 recorded).
The hole does not affect the label rebuild for test rows (a label looks forward in time, and everything from the start of the test period is in test.csv); it only means the test rows' own history columns are as given, not recomputable.

## 3. Walk-forward on our hold-out (real labels only)

Hold-out = the latest 20% of the training rows (1,298 purchases, 2023-06-17 to 2025-02-15). Deployed classifier settings (random forest with the tuned hyperparameters and feature-selection vote of the saved bundle) and deployed regressor (linear regression on log1p), **no re-tuning**;
at each retrain date the pipelines are refit on all rows dated at least 98 days earlier (the feature selection inside the pipeline is refit too, like the preprocessing, so the hold-out never influences it). Threshold: the saved 0.5533, or re-estimated at each retraining from the out-of-fold probabilities
of the rows available then (it moved between 0.521 and 0.589).

| Retraining | Retrains | ROC-AUC | Customer-weighted ROC-AUC | F1, saved threshold | F1, re-estimated threshold | Regressor RMSE (returners) | MAE | Mean predicted spend / real (2,206 EUR) | Training time (classifier; + threshold re-estimation) |
|---|---|---|---|---|---|---|---|---|---|
| (a) once, before the hold-out | 1 | 0.8002 | 0.7660 | **0.7915** | 0.7896 | **2,282** | **1,214** | 1,584 (**71.8%**) | 2 s (+6 s) |
| (b) every 3 months | 7 | 0.8003 | 0.7694 | 0.7858 | 0.7879 | 2,382 | 1,267 | 1,676 (76.0%) | 18 s (+49 s) |
| (c) every month | 20 | **0.8022** | 0.7685 | 0.7907 | **0.7913** | 2,390 | 1,273 | 1,687 (76.5%) | 53 s (+139 s) |

(The "once" row reproduces the saved model's hold-out numbers up to a boundary effect of the calendar-day rule on which training rows qualify: ROC-AUC 0.8002 vs 0.8011.)

**Paired comparison over the 20 calendar months of the hold-out, monthly retraining (c) minus once (a):**

| Metric | Mean difference | Sd | Months where (c) is better | Paired t-test p | Wilcoxon p |
|---|---|---|---|---|---|
| ROC-AUC | +0.0018 | 0.0174 | 12 of 20 | 0.65 | 0.31 |
| F1, saved threshold | -0.0044 | 0.0283 | 6 of 20 | 0.49 | 0.78 |
| F1, re-estimated threshold | -0.0004 | 0.0278 | 10 of 20 | 0.95 | 0.21 |
| Mean predicted / real spend of returners | +3.7 points | | | 0.034 | |

**Result: retraining does not measurably help our tuned classifier.** Monthly retraining moves the ROC-AUC by +0.002 and the F1 by about -0.004 to 0, all inside the month-to-month noise (the monthly ROC-AUC itself ranges from 0.70 to 0.93).
Re-estimating the threshold at each step does not change this. **The regressor's underestimate shrinks only a little**: 71.8% -> 76.0% -> 76.5% of the real mean (the paired monthly gain of 3.7 points is significant at p = 0.034), and the RMSE gets worse (2,282 -> 2,390 EUR),
so drift explains part of the 29% underestimate (the rest is the log back-transform, `REGRESSOR_BIAS.md`) but retraining on more data alone does not fix it.

**Why the outside check saw a gain and we do not.** The outside check used simplified models. With the config's *untuned default* parameters inside our pipeline (`walk_forward_context.py`), ROC-AUC once -> monthly is: XGBoost 0.770 -> 0.783 (+0.013), random forest 0.792 -> 0.800 (+0.008; monthly better in 15 of 20 months, p = 0.045),
histogram gradient boosting 0.795 -> 0.798, logistic regression 0.801 -> 0.798. Weaker, higher-variance models profit from fresh data; our tuned random forest (and logistic regression) already sits at the level they reach (0.800), so there is little left to gain.

## 4. What it costs
Training time grows with the number of retrainings (2 s once, 18 s every 3 months, 53 s monthly for the classifier alone; 139 s more if the threshold is re-estimated each time) which is small here. The real cost is organisational: a monthly retrain needs the labels of the last
months rebuilt or collected, and a monitoring routine for the retrained model.

## 5. The walk-forward Kaggle candidate (built, OFF, pending the TA's approval)

`python main.py predict --walk-forward` predicts test.csv window by window (config `walk_forward`, `enabled: false` by default; the command refuses to run while it is off). For the window starting at *s* (every month from the first test date, 17 windows) the saved pipelines are refit on
train.csv plus the test rows dated at least 98 days before *s*, with those test rows' labels (and spends, from `Total a Pagar`) **rebuilt from purchases dated before *s* only**, and predict that window's rows. The result goes to **new** files, `results/ATI_Group_17_WalkForward_candidate.csv` and
`results/spend_predictions_WalkForward_candidate.csv`, never to an official Version file (the command refuses such a name). The saved threshold is used at every retraining (`reestimate_threshold: false`; section 3 shows no gain from re-estimating it).

Tests (`tests/test_walk_forward.py`): the labels rebuilt at *s* equal a brute-force rebuild and do not change when purchases dated on or after *s* are removed or rewritten; every training set holds only rows at least 98 days older than the window start; and rewriting **everything**
dated from a given month on (features, purchases, labels) leaves every prediction of an earlier window bit-for-bit unchanged (and the same test fails if an earlier window is rewritten, so it can detect a leak).

On the real test set the candidate predicts 780 of 986 purchases to return (79.1%) and **differs from `ATI_Group_17_Version14.csv` in 10 of 986 rows (1.0%)**. The training sets grow from 6,469 rows (windows up to 2025-08) to 7,214 rows (the last window, with 745 test rows whose labels were rebuilt).

## 6. Recommendation

1. **Keep the single-training submission as the official one.** On our hold-out the tuned classifier gains nothing measurable from retraining (ROC-AUC +0.002, F1 -0.004 to 0, p > 0.4), which is consistent with the small number of rows the candidate would change (10 of 986).
2. **Report it as a finding**: retraining helps weak or untuned models (XGBoost +0.013, untuned random forest +0.008), not a tuned one; it narrows the spend underestimate by only 4 points and raises its RMSE.
3. **If the TA approves**, the candidate file can be generated in about a minute and is a low-cost, low-risk extra submission to test the idea on the real period (the test period is 16 months, so drift could matter more there than on our hold-out, which we cannot know in advance). Until then the switch stays off.
