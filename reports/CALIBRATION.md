# Calibration of the classifier probabilities

Reproduce with `python main.py calibration` (plot: `calibration/reliability.png`, tables: `calibration/summary.txt`).
Setting: the deployed classifier's tuned pipeline (**logistic regression**) **refit on the training part only**, evaluated on the hold-out (latest 20% of the rows, 1,298 purchases). The calibrators (`CalibratedClassifierCV`, sigmoid or isotonic) are fitted on the
out-of-fold probabilities of the date-gap folds of the training part. Observed return rate: 0.549 on the training part, 0.603 on the hold-out.

![reliability](calibration/reliability.png)

## Before and after

| | raw | sigmoid | isotonic |
|---|---|---|---|
| Hold-out Brier score (lower is better) | 0.1858 | **0.1824** | 0.1841 |
| Hold-out expected calibration error (10 bins) | 0.0736 | 0.0544 | **0.0513** |
| Hold-out log-loss | 0.5465 | **0.5405** | 0.5418 |
| Mean predicted probability on the hold-out (observed 0.603) | 0.538 | 0.553 | 0.554 |
| CV Brier, cross-fitted, folds 2-5 | **0.1902** | 0.1929 | 0.1923 |
| CV ECE, cross-fitted | 0.0523 | 0.0445 | **0.0433** |
| CV F1 at its own threshold, folds 2-5 | 0.7438 ± 0.0078 | 0.7429 ± 0.0091 | 0.7436 ± 0.0102 |
| Hold-out F1 at the threshold of that column | 0.7815 | 0.7738 | 0.7528 |

(The CV columns calibrate fold *k* with a calibrator fitted on the out-of-fold rows of the folds before it, so no row is calibrated by a calibrator that has seen it; the first fold has no earlier data and is left out, for all three columns alike.
The last row re-optimises a threshold on those cross-fitted probabilities; it is **not** the deployed threshold.)

## Reading it

- **The logistic regression is already close to calibrated.** It is a little **under-confident in the lower half**: purchases scored 0.3-0.5 returned 0.49 to 0.60 of the time on the hold-out, and the average prediction is 0.54 against 0.60 observed (the hold-out has more returners than the training part). From about 0.7 upwards it is accurate.
  (The random forest used in earlier rounds was over-confident in the middle instead, Brier 0.1917.)
- **Calibration helps only a little.** On the hold-out it lowers the Brier score by 0.002-0.003 and the calibration error by about a quarter; in the cross-fitted CV the Brier score is slightly **worse** with either method (0.1923-0.1929 against 0.1902), while the ECE is slightly better. We keep `calibration.method: isotonic` (the setting the saved model was trained with); the gain is small and it should not be sold as more.
- **The decision does not change.** The deployed decision compares the **raw** probability with the out-of-fold threshold **0.3576**. The same decision on the calibrated scale uses the **calibrated threshold 0.4000** (the calibrator applied to the raw threshold, stored in the model); the two agree on every row, because the calibrator keeps the order.
- **Where the calibrated probability is used:** the client and the dashboard show it (next to the calibrated threshold), and the value-weighted spend and the value at risk multiply it with the predicted spend. On test.csv the mean probability is 0.601 raw and 0.600 calibrated, so those totals hardly differ.
  The SHAP explanations explain the raw model (the one that decides).
- Isotonic is a step function, so it creates ties (see the histogram) and its thin bins (7 and 2 purchases) are noisy; sigmoid is the smoother choice.
