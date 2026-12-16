# How sure are we about the spend? Intervals and a revenue range

Reproduce: `python reports/experiments/cv_choices.py` (the CV checks that make the choices; output `reports/experiments/cv_choices_output.txt`) and `python reports/experiments/conformal_eval.py` (the hold-out, final check only; output `reports/experiments/conformal_eval_output.txt`). Code: `src/conformal.py`, `src/revenue_range.py`; settings: the `conformal` block of `config.yaml`.
Everything is estimated on **out-of-fold** predictions of the date-gap folds of the training part (returners only; the models of the current config: logistic regression for the probabilities, calibrated with isotonic regression, and the linear regression on log1p(spend) with the regressor's own preprocessing).
The hold-out (the latest 20% of the rows, 1,298 purchases, 694 returners with a known spend) is **only the final check**: it chooses nothing.

## How the choices were made

Two choices were first made after looking at the hold-out (which interval version is the default; pooled or matched error draws in the revenue simulation). That is not clean, so both were **re-decided on the CV folds only**, with the rule written down before looking (`reports/experiments/cv_choices.py`):

- *Intervals*: for each date-gap fold from the second on, the scores of the earlier folds calibrate the interval that is checked on that fold (weights counted back from the start of the fold). The version with the smaller mean distance of the coverage from the target wins (within 0.01: the narrower).
- *Revenue*: for each fold from the second on, the validation period is simulated with only what was known then (errors and market spread from data dated before the fold's start minus the 98-day gap, the calibrator fitted on the earlier folds' out-of-fold probabilities, the regressor trained on the fold's training rows) and compared with the fold's real total.
  The method with the smaller mean absolute bias wins (within 2 points: the one whose range contains the real total more often).

**Result: both defaults are confirmed by the CV folds, nothing changed**: intervals **weighted, half-life 120 days**; revenue **matched draws with the noise-corrected market factor**. The hold-out numbers below are the final check; they agree with the CV choice (they did not decide it). One caveat: the half-life is picked on the same folds on which the two versions are compared, which slightly favours the weighted version (the plain version is the "infinite half-life" row of the same table, so it had its chance).

## What an interval means

The regressor gives one number per customer, "if this customer returns, they will spend about X". An 80% interval says: **in about 80 of 100 customers like this one, the real spend lies inside the interval**. It is not a guarantee for one customer; it is a promise about the long run, and
it only holds if the future behaves like the past errors the interval was built from.

How it is built (split conformal prediction): take the errors the model made on rows it had not seen (the out-of-fold errors, measured on the log scale, `|log1p(real) - log1p(predicted)|`), find the error size that 80% of them stayed below (with a small correction for having a finite number of them),
and put that margin around every new prediction on the log scale. Back on the euro scale the interval is asymmetric (a prediction of 800 EUR gives, for example, about 200 to 3,300 EUR): spending can fall by 100% at most but can rise a lot. The point prediction is always inside.

## Why the data are not exchangeable, and the weighted version

The textbook guarantee needs the errors to be *exchangeable*: past and future errors equally likely, like shuffling a deck of cards. Ours are not: customers' behaviour and spending level drift over time (returners spend 13% to 70% more in later folds than in earlier ones; hold-out +19% vs the training part),
and the model is trained on the past. So the errors of 2017 say less about the errors of 2025 than the errors of 2023 do.

The **weighted** version (Barber, Candes, Ramdas & Tibshirani, 2023, *Conformal prediction beyond exchangeability*) gives every past error a weight that halves every `half_life_days` of age, so recent errors count more.

## CV check of the interval version (the decision), level 80%

Coverage and median width (EUR) of the interval on each CV fold (four folds, 435 to 442 returners each), calibrated only with the earlier folds:

| Fold (validation from) | Plain: coverage | Plain: median width | Weighted 120 d: coverage | Weighted: median width |
|---|---|---|---|---|
| 2 (2018-05) | 89.6% | 6,266 | 89.6% | 6,303 |
| 3 (2019-08) | 87.1% | 4,302 | 85.7% | 3,764 |
| 4 (2020-10) | 87.3% | 3,678 | 83.5% | 3,136 |
| 5 (2021-10) | 85.7% | 3,504 | 79.8% | 2,759 |
| **mean** | **87.4%** (distance from 80%: 0.074) | 4,438 | **84.6%** (0.048) | **3,991** |

Both versions over-cover in the CV (the older errors were larger than the recent ones); the weighted version is closer to the target in three folds out of four and 10% narrower, and falls below 80% only once (79.8%, fold 5). At the 90% level: plain 92.8% (distance 0.028, median width 7,249), weighted 91.6% (0.026, 6,144). **The weighted version wins at both levels.**
The half-life, same folds, level 80% (infinite = plain): 60 d: coverage 83.6% (distance 0.053), **120 d: 84.6% (0.048)**, 240 d: 85.6% (0.056), 480 d: 86.3% (0.063), 960 d: 87.0% (0.070), infinite: 87.4% (0.074); the 120-day half-life is closest to the target.
The quantiles stored in the saved regressor (log scale, 80% / 90%): plain 1.50 / 2.04, weighted 1.32 / 1.69 (the regressor retrained with the current config).

## Final check on the hold-out (694 returners with a known spend)

| Level | Version | Coverage | Mean width (EUR) | Median width (EUR) | Q1 | Q2 | Q3 | Q4 | Top 10% spenders |
|---|---|---|---|---|---|---|---|---|---|
| 80% | plain | 87.5% | 6,849 | 3,017 | 86.2% | 86.7% | 87.9% | 89.0% | 95.7% |
| 80% | **weighted (120 days)** | **82.3%** | **5,595** | **2,465** | 80.5% | 80.3% | 82.2% | 86.1% | 87.1% |
| 90% | plain | 94.7% | 12,386 | 5,456 | 94.8% | 94.2% | 94.3% | 95.4% | 97.1% |
| 90% | weighted (120 days) | 90.1% | 7,974 | 3,512 | 89.1% | 89.0% | 90.8% | 91.3% | 95.7% |

(Q1 to Q4 are the four chronological quarters of the hold-out returners, 173 each, 2023-06 to 2025-02; the top 10% are the returners who really spent at least 5,456 EUR.)

- **The hold-out agrees with the CV**: weighted is closer to the target (82.3% vs 87.5%) and **18% narrower** (median 2,465 vs 3,017 EUR). It is the **default** (`conformal.version: weighted`).
- **No quarter falls clearly below its target** (the lowest cells are 80.3% and 80.5% for the 80% weighted interval, 89.0% for the 90% one). The worry that plain conformal would drop below the target as the spend drifts did not happen: the *level* of the spend drifts (the predictions are too low), but the *size of the errors* did not grow
  with time; the old errors were if anything larger than the recent ones, so the plain interval is **too wide, not too narrow**.
- Top spenders are covered more often than average (87.1%): their errors on the log scale are smaller, so one constant margin is conservative for them and tight for small spenders.
- The intervals are **wide** (median 2.5 thousand EUR for an 80% interval around a typical prediction of about 900 EUR): the spend of a single customer is genuinely hard to predict (median log error 0.8, i.e. a factor of 2.2). That is the honest message: the point prediction is a typical value, not a forecast to the euro.

Where it is shown: the 80% interval is in `python main.py client` (for a predicted returner), in the dashboard customer view, and as `spend_lower` / `spend_upper` in `results/spend_predictions_detailed.csv` (never in the Kaggle file or the official spend file). The quantiles are stored in the saved regressor (`conformal`) at train time.

## The revenue range (simulation, analysis only)

*Historical: ran against commit 273fd83; the revenue-range simulation was removed from the pipeline afterwards (tested, not adopted).*

The revenue range is **only in the `evaluate` report** (section 8), not in the client or the dashboard: it is an analysis of how uncertain a total is, and the per-customer intervals above are what a user sees.

For the total of the next 90 days we simulate 10,000 periods. In each period every customer returns with its **calibrated probability**, and if it returns it spends the model's prediction combined with **one past out-of-fold error drawn at random** (recent errors are more likely, with the same weights as above).
Customers are not independent (a good or a bad season moves everybody), so each simulated period is also multiplied by **one shared market factor**, drawn (log-normal, mean 1) with the spread of the log change of the average spend between consecutive 90-day blocks of the past. We then take the median and the central 80% of the 10,000 totals.

Assumptions: the past errors are a fair picture of the future ones (as for the intervals); the calibrated probabilities are right on average (isotonic calibration); returns are independent given the probabilities; the market factor has the spread seen in the past blocks. The block averages of a heavy-tailed spend also carry sampling noise, so the plain spread (0.38 on the log scale) overstates the real drift;
the default subtracts the estimated noise (0.33).

### CV check of the error draws (the decision): pooled vs matched

"Pooled" draws any past error for any customer; "matched" draws among the errors of customers with a similar predicted spend (the log-scale errors depend on the predicted level: out-of-fold, by quintile of the prediction, mean error +0.26, +0.08, +0.20, +0.07, -0.27: the high predictions are too high). Each CV fold from the second on, with market factor (noise-corrected spread 0.29 to 0.39):

| Fold (validation from) | Customers | Real total (EUR) | Pooled: expected, bias | Pooled: 80% range holds the real total? | Matched: expected, bias | Matched: range holds it? |
|---|---|---|---|---|---|---|
| 2 (2018-04) | 814 | 873,738 | 2,468,710, +183% | no | 1,859,955, +113% | no |
| 3 (2019-08) | 829 | 881,840 | 1,863,776, +111% | no | 1,222,114, +39% | yes |
| 4 (2020-11) | 814 | 950,294 | 960,685, +1% | yes | 774,428, -19% | yes |
| 5 (2021-11) | 829 | 852,428 | 1,669,725, +96% | no | 1,242,733, +46% | yes |
| **mean** | | | **mean |bias| 98%, inside 1 of 4** | | **mean |bias| 54%, inside 3 of 4** | |

**Matched wins clearly on the CV** (|bias| 54% vs 98%; the real total inside the range in 3 of 4 folds vs 1 of 4), so it stays the default. But **both overstate the revenue on the CV folds**, and that deserves a plain statement: the simulation knows only errors dated before the fold, and these were *larger and more positive* than the fold's own
(mean known error +0.66, +0.35, +0.14, +0.13 on the log scale against +0.09, -0.20, +0.05, -0.10 inside the folds themselves; the early regressors were trained on very little data and under-predicted, which the later ones do not), and in folds 2 and 5 the calibrated probability also over-predicts the return rate (66.9% vs 52.8%, 58.1% vs 49.1%).
So on the CV folds the simulated total is too high by up to a factor of two early on; the hold-out (below) is much closer because by then the errors are those of a well-trained model. **Do not read the range as a precise forecast of the future total; read it as a measure of how far apart plausible totals are.**

### Final check on the hold-out (1,209 customers with a known spend; real total 1,530,621 EUR)

| Error draws | Market factor | Expected total | Median | 80% range | Width / median | Real total inside | Quarters covered (4 / calendar 8) |
|---|---|---|---|---|---|---|---|
| matched | none | 1,401,971 | 1,399,821 | 1,323,983 - 1,480,575 | 11% | no | 1/4 and 4/8 |
| matched | plain spread 0.38 | 1,401,971 | 1,310,688 | 805,902 - 2,114,605 | 100% | yes | 4/4 and 7/8 |
| **matched** | **noise-corrected 0.33 (default)** | 1,401,971 (-8% vs real) | **1,331,410** | **867,469 - 2,027,855** | **87%** | **yes** | **4/4 and 7/8** |
| pooled | none | 1,749,080 | 1,744,762 | 1,591,948 - 1,912,003 | 18% | no | 3/4 and 6/8 |
| pooled | noise-corrected 0.33 | 1,749,080 (+14% vs real) | 1,658,178 | 1,073,043 - 2,558,507 | 90% | yes | 4/4 and 6/8 |

On the hold-out the two methods both contain the real total with the market factor (matched -8%, pooled +14%); the CV, not the hold-out, is what separates them. (An earlier version of this report, with another classifier and the regressor's unified settings, saw pooled +40% against matched +7% on the hold-out; the ordering is the same.)

**The biggest uncertainty in total revenue is the overall market level (shared swings between periods), not individual customers.** Without the market factor the range is only **11% of the median wide** (1.32 to 1.48 million EUR) and **misses the real total** (also in 3 of 4 quarters): independent customers average out, but the real total moves with the spending level, which no customer-level error captures.
With the market factor (spread 0.33) the range is **87% of the median wide** (0.87 to 2.03 million EUR) and contains the real total in all four quarters and in 7 of 8 calendar quarters. The same on the CV folds: without the factor the range contained the real total in **0 of 4** folds (width 16% of the median), with it in 3 of 4 (width 92%).
So the range is **honest but wide**: next quarter's revenue of 1,209 customers is somewhere between about 0.9 and 2.0 million EUR with 80% confidence.

## Which version is the default and why

- Intervals: **weighted, half-life 120 days**: decided on the CV folds (closer to 80% at both levels, 10% narrower), confirmed on the hold-out (82.3% vs 87.5%, 18% narrower).
- Revenue: **matched draws with the noise-corrected market factor**: decided on the CV folds (mean |bias| 54% vs 98%, real total inside the range in 3 of 4 folds vs 1 of 4); without the market factor the range is too narrow to be true (0 of 4 folds, hold-out miss).
- Both can be changed in `config.yaml` (`conformal`); `plain` and `pooled` are kept for comparison.

## Check with the retrained models

The deployed models (linear regression with its own settings; classifier: logistic regression) store the same blocks in the bundles (half-life 120 days; quantile 1.32 at 80% weighted, 1.50 plain; market spread 0.33). `python main.py evaluate` on its hold-out gives
**"Expected revenue next 90 days (hold-out customers): 1,290,791 EUR (80% range 840,878 - 1,973,561 EUR)"** against a real total of 1,530,621 EUR (inside the range), and the real total is inside the 80% range in all four chronological quarters.
Without the market factor the range would be 1,286,905 - 1,439,445 EUR (11% of the median wide).
