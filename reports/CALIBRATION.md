# Calibration of the classifier probabilities

Reproduce with `python main.py calibration` (plot: `calibration/reliability.png`, tables: `calibration/summary.txt`).
Setting: the saved classifier's tuned pipeline (random forest) **refit on the training part only**, evaluated on the hold-out
(latest 20% of the training rows, 1,300 purchases). The calibrators (`CalibratedClassifierCV`, sigmoid or isotonic) are fitted on the
out-of-fold probabilities of the date-gap folds of the training part. Observed return rate: 0.549 on the training part, 0.603 on the hold-out.

![reliability](calibration/reliability.png)

## Before and after

| | raw | sigmoid | isotonic |
|---|---|---|---|
| Hold-out Brier score | 0.1917 | 0.1816 | **0.1804** |
| Hold-out expected calibration error (10 bins) | 0.0945 | 0.0471 | **0.0297** |
| Hold-out log-loss | 0.5576 | 0.5411 | 0.5416 |
| Mean predicted probability on the hold-out (observed 0.603) | 0.693 | 0.601 | 0.597 |
| CV Brier, cross-fitted, folds 2-5 | 0.2060 | 0.1955 | **0.1947** |
| CV ECE, cross-fitted | 0.1201 | 0.0589 | 0.0611 |
| CV F1 at its own threshold, folds 2-5 | 0.7444 ± 0.0079 | 0.7457 ± 0.0083 | 0.7442 ± 0.0059 |
| Hold-out F1 | 0.7832 | 0.7820 | 0.7832 |
| SHAP base value of the saved model (mean prediction over the 200 background rows) | 67.1% | | 58.9% |
| Mean prediction on test.csv | 72.9% | | 65.1% |

(The CV columns calibrate fold *k* with a calibrator fitted on the out-of-fold rows of the folds before it, so no row is calibrated by a
calibrator that has seen it; the first fold has no earlier data and is left out, for all three columns alike.)

## Reading it

- The raw random forest is **over-confident in the middle of the range**: purchases scored 0.4-0.8 return 10 to 20 points less often than scored
  (e.g. scored 0.65 -> 51% returned, scored 0.75 -> 63%), and the average prediction on the hold-out is 0.693 against 0.603 observed. At the top (0.8-1.0) it is accurate.
- Both calibrators fix this: the Brier score falls by about 0.011 (6%) on the hold-out and about 0.011 in CV, the calibration error by two thirds,
  and the mean prediction matches the observed rate (0.60). **Isotonic is slightly better** on Brier and ECE and is the default
  (`calibration.method`); it is a step function, so it creates ties (see the histogram) and one thin bin (0.1-0.2, only 2 purchases) is noisy; sigmoid is the smoother choice.
- **The decision does not change.** Both methods are monotone, so the ranking is the same, and with the threshold re-optimised the CV F1 is 0.7442 (isotonic) and
  0.7457 (sigmoid) against 0.7444 raw: differences of 0.001, far inside the fold std (0.006-0.008). Calibration therefore does **not** improve CV F1, and the
  decision threshold (0.5468) and the Kaggle submission keep using the raw probabilities, as intended.
- **Where the calibrated probability is used:** the dashboard's *value-weighted spend* (calibrated probability x spend-if-returning), because a value built by multiplying a probability
  should use a probability that is right on average; and the client shows it next to the raw one. The SHAP explanations still explain the raw model (the one that decides), so their base value is
  67.1%; on the calibrated scale the average would be 58.9%. Calibration lowers the value-weighted spend overall (about 10% on test.csv, 72.9% -> 65.1% mean probability).
- Caveat: the hold-out return rate (0.603) is higher than the training part's (0.549), so part of the gap between the raw mean (0.693) and the observed one is that the
  calibrator was fitted on earlier, lower-return periods; the CV columns, which only use earlier folds to calibrate later ones, show the same improvement.
