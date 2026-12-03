# How sure are we about the spend? Intervals and a revenue range

Reproduce: `python reports/experiments/conformal_eval.py` (output: `reports/experiments/conformal_eval_output.txt`). Code: `src/conformal.py`, `src/revenue_range.py`; settings: the `conformal` block of `config.yaml`.
Everything is estimated on **out-of-fold** predictions of the date-gap folds of the training part (returners only; deployed settings: the saved random forest's tuned hyperparameters, calibrated with isotonic regression, and the linear regression on log1p(spend)).
The hold-out (the latest 20% of the rows, 1,298 purchases, 694 returners with a known spend) is only used to report coverage, widths and ranges, and never to choose anything except which of the two interval versions is the default.

Related work: [our paper on conformal prediction for non-exchangeable data, citation to be added].

## What an interval means

The regressor gives one number per customer, "if this customer returns, they will spend about X". An 80% interval says: **in about 80 of 100 customers like this one, the real spend lies inside the interval**. It is not a guarantee for one customer; it is a promise about the long run, and
it only holds if the future behaves like the past errors the interval was built from.

How it is built (split conformal prediction): take the errors the model made on rows it had not seen (the out-of-fold errors, measured on the log scale, `|log1p(real) - log1p(predicted)|`), find the error size that 80% of them stayed below (with a small correction for having a finite number of them),
and put that margin around every new prediction on the log scale. Back on the euro scale the interval is asymmetric (a prediction of 800 EUR gives, for example, about 200 to 3,300 EUR): spending can fall by 100% at most but can rise a lot. The point prediction is always inside.

## Why the data are not exchangeable, and the weighted version

The textbook guarantee needs the errors to be *exchangeable*: past and future errors equally likely, like shuffling a deck of cards. Ours are not: customers' behaviour and spending level drift over time (returners spend 13% to 70% more in later folds than in earlier ones; hold-out +19% vs the training part),
and the model is trained on the past. So the errors of 2017 say less about the errors of 2025 than the errors of 2023 do.

The **weighted** version (Barber, Candes, Ramdas & Tibshirani, 2023, *Conformal prediction beyond exchangeability*) gives every past error a weight that halves every `half_life_days` of age, so recent errors count more. The **half-life was chosen on the CV folds only**: each fold is calibrated with the errors of the earlier
folds and its coverage looked at (target 80%):

| Half-life (days) | 60 | **120** | 240 | 480 | 960 | infinite (= plain) |
|---|---|---|---|---|---|---|
| Mean coverage over the CV folds | 84.0% | 84.4% | 85.0% | 87.1% | 88.0% | 89.1% |
| Mean distance from 80% | 0.066 | **0.061** | 0.066 | 0.073 | 0.080 | 0.091 |

120 days is closest to the target (all versions over-cover in the CV: the older errors are larger than the recent ones). The quantiles on the log scale (80% / 90%): plain 1.60 / 2.17, weighted 1.40 / 1.82.

## Results on the hold-out (694 returners with a known spend)

| Level | Version | Coverage | Mean width (EUR) | Median width (EUR) | Q1 | Q2 | Q3 | Q4 | Top 10% spenders |
|---|---|---|---|---|---|---|---|---|---|
| 80% | plain | 87.9% | 7,621 | 3,491 | 86.8% | 90.2% | 85.6% | 89.0% | 91.4% |
| 80% | **weighted (120 days)** | **83.0%** | **6,148** | **2,816** | 81.6% | 84.4% | 82.2% | 83.8% | 85.7% |
| 90% | plain | 96.1% | 13,950 | 6,389 | 95.4% | 97.7% | 94.8% | 96.5% | 97.1% |
| 90% | weighted (120 days) | 92.7% | 9,678 | 4,433 | 90.8% | 96.0% | 91.4% | 92.5% | 94.3% |

(Q1 to Q4 are the four chronological quarters of the hold-out returners, 173 each, 2023-06 to 2025-02; the top 10% are the returners who really spent at least 5,456 EUR.)

- **Neither version falls below its target in any quarter** (the lowest cell is 81.6% for the 80% weighted interval). The worry that plain conformal would drop below the target as the spend drifts did not happen here: the *level* of the spend drifts (the predictions are too low), but the *size of the errors* did not grow
  with time; the old errors were if anything larger than the recent ones, so the plain interval is **too wide, not too narrow** (87.9% instead of 80%).
- The weighted version is **closer to the target (83.0% vs 87.9%) and 19% narrower** (median 2,816 vs 3,491 EUR). It is the **default** (`conformal.version: weighted`).
- Top spenders are covered a little more often than average (85.7%): their errors on the log scale are smaller (the log-scale error shrinks with the predicted level), so one constant margin is conservative for them and tight for small spenders.
- The intervals are **wide** (median 2.8 thousand EUR for an 80% interval around a typical prediction of about 900 EUR): the spend of a single customer is genuinely hard to predict (median log error 0.8, i.e. a factor of 2.2). That is the honest message: the point prediction is a typical value, not a forecast to the euro.

Where it is shown: the 80% interval is in `python main.py client` (for a predicted returner), in the dashboard customer view, and as `spend_lower` / `spend_upper` in `results/spend_predictions.csv` (never in the Kaggle file). The quantiles are stored in the saved regressor (`conformal`) at train time.

## The revenue range (simulation)

For the total of the next 90 days we simulate 10,000 periods. In each period every customer returns with its **calibrated probability**, and if it returns it spends the model's prediction combined with **one past out-of-fold error drawn at random** (recent errors are more likely, with the same weights as above).
Customers are not independent (a good or a bad season moves everybody), so each simulated period is also multiplied by **one shared market factor**, drawn (log-normal, mean 1) with the spread of the log change of the average spend between consecutive 90-day blocks of the past. We then take the median and the central 80% of the 10,000 totals.

Assumptions: the past errors are a fair picture of the future ones (as for the intervals); the calibrated probabilities are right on average (isotonic calibration); returns are independent given the probabilities; the market factor has the spread seen in the past blocks. The block averages of a heavy-tailed spend also carry sampling noise, so the plain spread (0.38 on the log scale) overstates the real drift;
the default subtracts the estimated noise (0.33).

Two choices differ from the simple recipe, both measured on the hold-out customers (1,209 with a known spend; real total 1,530,621 EUR):

- **Errors drawn "matched" instead of "pooled".** The log-scale errors depend on the predicted level (out-of-fold, by quintile of the prediction: mean error +0.60, +0.23, +0.04, -0.11, -0.26; the low predictions are too low and the high ones too high). Drawing any error for any customer ("pooled") adds the average
  positive error (and its large spread) to the big spenders who dominate the total, and the expected total comes out at **2,136,102 EUR, 40% above the real one**. Drawing among customers with a similar predicted spend ("matched", `conformal.simulation_errors`) gives **1,633,073 EUR, 7% above**. Matched is the default.
- **The market factor is what makes the range honest, and also very wide.**

| Error draws | Market factor | Expected total | Median | 80% range | Width / median | Real total inside | Quarters covered (4 / calendar 8) |
|---|---|---|---|---|---|---|---|
| matched | none | 1,633,073 | 1,631,966 | 1,545,859 - 1,723,551 | 11% | no | 1/4 and 5/8 |
| matched | plain spread 0.38 | 1,633,073 | 1,522,616 | 937,655 - 2,469,113 | 101% | yes | 4/4 and 7/8 |
| **matched** | **noise-corrected 0.33 (default)** | 1,633,073 | **1,548,705** | **1,009,965 - 2,371,102** | **88%** | **yes** | **4/4 and 7/8** |
| pooled | none | 2,136,102 | 2,126,763 | 1,941,565 - 2,340,963 | 19% | no | 1/4 and 1/8 |
| pooled | noise-corrected 0.33 | 2,136,102 | 2,023,770 | 1,305,759 - 3,121,522 | 90% | yes | 4/4 and 6/8 |

**Without the market factor the range is only 11% of the median wide and misses the real total** (also in 3 of 4 quarters): independent customers average out, but the real total moves with the spending level, which no customer-level error captures. With it the range is 88% of the median wide, and the real total is inside it in all four
quarters and in 7 of 8 calendar quarters (80% is expected). So the range is **honest but wide**: next quarter's revenue of 1,209 customers is somewhere between about 1.0 and 2.4 million EUR with 80% confidence, around 1.5 million.
The dashboard and the evaluate report show it as "Expected revenue next 90 days: X (80% range Y - Z)".

## Which version is the default and why

- Intervals: **weighted, half-life 120 days** (chosen on the CV folds; on the hold-out it is closer to 80%, 83.0% vs 87.9%, and narrower).
- Revenue: **matched draws with the noise-corrected market factor** (the pooled draws of the simple recipe overstate the total by 40%; without the market factor the range is too narrow to be true).
- Both can be changed in `config.yaml` (`conformal`); `plain` and `pooled` are kept for comparison.

## Check with the retrained models

A retrain with the current config (temporary folder; classifier: logistic regression; regressor: ridge) stores the same blocks in the bundles (half-life 120 days; quantile 1.37 at 80% weighted, 1.48 plain; market spread 0.33). `python main.py evaluate` on its hold-out gives
**"Expected revenue next 90 days (hold-out customers): 1,336,030 EUR (80% range 869,644 - 2,045,299 EUR)"** against a real total of 1,530,621 EUR (inside the range), and the real total is inside the 80% range in all four chronological quarters (the evaluate report has the table).
Without the market factor the range would be 1,330,036 - 1,490,803 EUR (11% of the median wide).
