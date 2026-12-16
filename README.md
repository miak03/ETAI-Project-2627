# ETAI-Project-2627
Everything &amp; Then Some. Will They Return, and How Much Will They Spend?

Using only information available at the time of a purchase, how well can we predict whether the customer will purchase again within 90 days?

## Group

**Group_17**

| Student # | Name |
|---|---|
| 20260617 | Daniely da Silva Machado |
| 20260629 | Massimo Cy Stocker |
| 20260621 | Mia Kaplan |
| 20260658 | Miguel Pereira Guerreiro |

## Data

Data lives in `data/Project_data/`.

| File | Description |
|---|---|
| `train.csv` | 6,534 historical purchase occasions, with both targets (`repeat_purchase_90d`, `spend_next_90d`). 40 columns. |
| `test.csv` | 986 later purchase occasions with the same predictors but no targets. 38 columns. |
| `clientes.csv` | Optional customer-level table (13 columns), joined on `customer_id`. |
| `sample_submission.csv` | Required Kaggle submission structure: `ID`, `repeat_purchase_90d`. |

**Targets** (only in `train.csv`):
- `repeat_purchase_90d` — 1 if the customer purchases again within 90 days, 0 otherwise (classification).
- `spend_next_90d` — total amount (EUR) the customer spends in later purchases within 90 days (regression). Never use it as a classification feature.

**Feature groups:** current purchase monetary values (gross/net/tax/shipping/discounts/cost), current purchase details, current categoricals (payment, salesperson, zone, transport, warehouse, document series), historical timing (recency, tenure, prior counts and gaps), rolling frequency/spend (30/90/180/365 days), and a `random_noise` field (assess whether it carries any signal).

## Core pipeline vs tested options

**The core: what the final model does.** Everything below is run by `python main.py` with the default `config.yaml`.

1. **Cleaning** (`clean_data`): row-wise validity rules; the decoy `random_noise` and the time proxy `document_series` are dropped.
2. **Features:** `clientes.csv` joined on `customer_id`, 12 row-wise engineered features, cyclical month and weekday.
3. **Preprocessing** inside the pipeline: median imputation, 1-99% winsorizing, robust scaling, rare levels grouped, target encoding.
4. **Feature selection:** `VoteSelector` (random forest, gradient boosting and L1 vote); the classifier keeps 27 columns, the regressor 12.
5. **Five tuned candidates** per task (Optuna) on expanding-window folds by date with a 98-day gap.
6. **One-standard-error choice**, on CV F1 for the classifier and CV RMSE for the regressor.
7. **Threshold** that maximises F1 on the out-of-fold probabilities (0.358).
8. **Refit** of the winner on all training rows.
9. **Output:** predictions, an 80% spend range for each predicted returner, and a drift check against the training data.

| Final models | Cross-validation | Hold-out (latest 20%) |
|---|---|---|
| **Classifier: logistic regression** | F1 0.752 ± 0.020 (rolling threshold: 0.741), ROC-AUC 0.789 | F1 0.783, ROC-AUC 0.796 |
| **Regressor: linear regression** on `log1p(spend)` | RMSE 2,130 ± 241 EUR | RMSE 2,320 EUR, MAE 1,224 EUR, R² 0.499 |

**Kaggle score of the submitted file (`ATI_Group_17_Version15.csv`): 0.812.**

**Tested options that are switched off or not adopted**

| Option | Result | Evidence |
|---|---|---|
| Ensemble (mean of four classifiers) | F1 gain not significant on 5 or 10 folds; not adopted | `reports/ENSEMBLE_CHECK.md` |
| Walk-forward (monthly) retraining | no significant gain for the tuned model; not used | `reports/WALK_FORWARD.md` |
| Bias correction of the spend | brings no total revenue closer to the real one; off | `reports/REGRESSOR_BIAS.md` |
| Other imputers (KNN, MICE, missForest) | no significant change; the median stays | `notebooks/missing_values.ipynb` |
| Other encoders and scalers | within noise or worse; target encoding and robust scaling stay | `notebooks/preprocessing_and_cross_validation.ipynb`, `notebooks/custom_scaler.ipynb` |
| Nested cross-validation | an extra estimate only (tuned scores optimistic by 0.004-0.014, measured on an earlier configuration, 3 Dec); does not change the model | `notebooks/tuning_and_ensembles.ipynb` |
| Revenue range by simulation | analysis only, in `evaluate`; not in the client or dashboard | `reports/CONFORMAL.md` |
| AdaBoost and oblique random forest | tied in CV, weaker on the hold-out; code removed | `notebooks/tuning_and_ensembles.ipynb` |

## Project structure

The repository has **one entry point**, `main.py`. Its commands are thin wrappers in `src/commands/` around
small modules in `src/`; every choice is in `config.yaml`, and every run is written down.

| File | What it does |
|---|---|
| `main.py` | The single entry point: with no command it runs the whole pipeline; commands run single steps (see below). |
| `config.yaml` | Every setting of the pipeline. |
| `src/commands/assess.py` | `assess`: **one** model on one task: no-model floor, untuned CV, tuning (+ optional nested CV), tuned CV, F1 threshold, hold-out evaluation. Adds a row to the scoreboard and writes a report. |
| `src/commands/compare.py` | `compare`: the same assessment for several models on the same folds, plus a comparison table and a corrected paired t-test against the best one. |
| `src/commands/train.py` | `train`: assesses the chosen model, refits it on all training rows and saves it (`models/`) together with a hash of the config. |
| `src/commands/predict.py` | `predict`: loads the saved models (never retrains) and writes the Kaggle submission and the spend predictions for `test.csv`. |
| `src/commands/client.py` | `client`: for one new purchase, the probability and decision of a repeat purchase and the expected spend. |
| `src/commands/dashboard.py` | `dashboard`: starts Streamlit on `app/dashboard.py`. |
| `app/dashboard.py` | The predictive dashboard (Streamlit), with model-score explanations, business hypotheses for review, and value-weighted predicted spend. |
| `src/commands/explain.py`, `src/explain_report.py` | `explain`: SHAP plots, cases and cross-checks for both saved models, written to `reports/explain/`. |
| `src/explain.py` | SHAP on the model step of a saved pipeline (shared by `explain`, `client` and the dashboard): scales, groups, reasons in words. |
| `src/history.py` | Purchase history of a customer (summary, purchase list, first-purchase context), shared by `client` and the dashboard. |
| `src/commands/evaluate.py`, `src/expected_spend.py` | `evaluate`: the official expected spend (spend if "returns", else 0) scored the way the shop sees it, written to `reports/EXPECTED_SPEND.md`. |
| `src/calibration.py`, `src/commands/calibration.py` | Probability calibration (isotonic / sigmoid) and the `calibration` command. |
| `src/conformal.py`, `src/revenue_range.py` | Conformal intervals for the spend (plain / recency-weighted) and the simulated revenue range (evaluate report only); stored in the saved regressor (`conformal`, `revenue_simulation`). |
| `src/drift.py` | Drift alarm: PSI of every feature the model uses (training deciles stored in the saved classifier); the alarm verdict uses only the behaviour features in `drift.alarm_features`. |
| `src/incentive.py` | Value at risk and the three segments of the dashboard's ranked list for action. |
| `src/walk_forward.py` | Walk-forward retraining: the 98-day rule, labels rebuilt from past purchases, month-by-month prediction. Evaluation only (`reports/WALK_FORWARD.md`): not used, no significant gain for the tuned model. |
| `src/bias_correction.py` | Optional bias correction of the regressor's EUR prediction (`regression.bias_correction`), factor stored in the saved regressor. |
| `reports/` | Tracked write-ups, indexed in reading order in `reports/README.md`: `FIXES_ROUND.md`, `CONFORMAL.md`, `DRIFT.md`, `WALK_FORWARD.md`, `ENSEMBLE_CHECK.md`, `REGRESSOR_BIAS.md`, `CLASSIFICATION_CHOICE.md`, `EXPLAINABILITY.md`, `CALIBRATION.md`, `EXPECTED_SPEND.md` and the generated plots / tables in `reports/explain/` and `reports/calibration/`. |
| `src/config.py` | Loading `config.yaml` and the config hash stored in the saved models. |
| `src/data.py` | Loading, joining `clientes.csv`, and building the model inputs (same code for training and new purchases). |
| `src/preprocessing.py` | Cleaning rules (`clean_data`) and the learned preprocessing inside the pipeline (impute, winsorize, scale, rare levels, target encoding). |
| `src/features.py` | Row-wise engineered features from the config, and date features. |
| `src/splits.py` | Date-gap folds and hold-out. |
| `src/model.py` | Model registry, `VoteSelector` feature selection, customer-weighted pipelines, `build_pipeline`. |
| `src/tuning.py` | Optuna tuning and nested cross-validation. |
| `src/metrics.py` | Scorers (EUR scorers for the regression), cross-validation with out-of-fold predictions, F1 threshold, hold-out and customer metrics, reports, paired t-test. |
| `src/experiment.py` | The steps the commands share: set up a task, assess a model, refit it. |
| `src/predict.py` | Prediction with the saved models (classification, then spend for the predicted returners). |
| `src/results.py` | Saving models, run reports, the scoreboard and the versioned submission. |
| `src/signal_check.py` | Permutation test of each feature's mutual information with the target (noise detection). |
| `notebooks/` | Exploration and decision notebooks. |

## Run the pipeline

**Python 3.14** (the saved models were trained with 3.14.6; the pinned packages need at least 3.12, and only 3.14 is tested). The versions in `requirements.txt` are exact (`==`), so the saved models load with the libraries they were trained with.
Create a virtual environment and install the requirements once, from the repository root.

**Windows (PowerShell or cmd)**
```bash
py -3.14 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If `py` is not available use `python -m venv venv` (check `python --version` first). If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window and activate again.

**Mac / Linux**
```bash
python3.14 -m venv venv          # or python3, if `python3 --version` says 3.14
source venv/bin/activate
pip install -r requirements.txt
```
On a Mac, XGBoost and LightGBM also need the OpenMP library: `brew install libomp`.

Then, with the environment active:

The `#` comments in the command blocks below work in PowerShell, Mac and Linux terminals. **Windows cmd** does not know them: type the command without the comment.

**The whole pipeline, one command**

```bash
python main.py            # uses the saved models and writes the predictions
python main.py --retrain  # retrains both tasks from scratch (~9 min), then predicts
```

**The trained models are included in the repository** (`models/classifier.joblib`, `models/regressor.joblib`: the ones behind the final Kaggle submission, `ATI_Group_17_Version15.csv`). So `python main.py` **reuses them and only predicts** (seconds); it prints `Models: REUSED`. It writes
`results/ATI_Group_17_VersionNN.csv` (the next free number; `Version01` in a fresh clone) and `results/spend_predictions.csv` (plus `results/spend_predictions_detailed.csv`). `python main.py --retrain` retrains from scratch and overwrites the two model files; a retrained model can differ slightly on another machine. Only `train` and `--retrain` write the model files; every other command just reads them.

It also retrains on its own if a model file is missing or was trained with a different config: it compares a hash of the `data`, `test_set`, `preprocessing`, `feature_engineering`, `feature_selection`, `cv`, `training`, `calibration`, `model`, `models`, `ensemble`, `selection`, `tuning` and `regression`
sections stored in each saved model. Changing `output` paths, `evaluation` or `nested_cv`, or editing comments, does not trigger a retraining.

**Single steps** (all accept `--config <file>`)

```bash
python main.py train                            # assess all models, pick one by the selection rule, save both (models/); ~9 min
python main.py train --task classification      # only one task (classification | regression | both)
python main.py predict                          # Kaggle submission + spend predictions for test.csv
python main.py client --id 10000006             # one purchase from test.csv
python main.py client --file data/new_purchase_example.csv   # example file: one test.csv purchase with a made-up ID
python main.py client --id 10000006 --history all   # list all of the customer's purchases (default: the last 10; --history 25 = the last 25)
python main.py client --id 10000006 --since 2025    # only the customer's purchases from 2025 on
python main.py client --json '{"customer_id": 519184, "Total Bruto": 582.05, "prior_purchase_count": 122}'
python main.py compare                          # all classifiers, same folds, comparison + paired t-test
python main.py compare --task regression        # all regressors
python main.py compare --models xgboost lightgbm
python main.py assess --model xgboost           # assess one classifier (a name; "auto" is only for train)
python main.py assess --task regression --model xgboost
python main.py explain                          # SHAP plots + cross-checks for both models -> reports/explain/ (trains first if no saved models)
python main.py evaluate                         # expected spend over ALL hold-out customers (non-returners = 0 EUR), four-case error split, baselines, big-spender and missing-spend checks -> reports/EXPECTED_SPEND.md
python main.py calibration                      # reliability plot + Brier score, raw vs calibrated probabilities -> reports/calibration/
python main.py dashboard                        # commercial dashboard in the browser (upload a CSV such as data/Project_data/test.csv)
```

The first time Streamlit runs on a computer, `python main.py dashboard` does not open a browser tab (so Streamlit cannot stop and ask for an e-mail address): open the printed address, http://localhost:8501, yourself.

Quoting the JSON differs by shell:

```bash
python main.py client --json '{"customer_id": 519184, "Total Bruto": 582.05}'          # Mac / Linux, PowerShell 7.3 or newer
python main.py client --json '{\"customer_id\": 519184, \"Total Bruto\": 582.05}'      # Windows PowerShell 5.1
python main.py client --json "{\"customer_id\": 519184, \"Total Bruto\": 582.05}"      # Windows cmd
```

Tests: `pytest -q` (or `python -m pytest tests`; the repository pytest configuration scopes discovery to `tests/`).

Outputs:
- `results/runs.csv` — the scoreboard: one row per assessed model (CV mean/std of the selection metric, untuned score, no-model floor, threshold, hold-out scores, tuned hyperparameters, per-fold scores).
- `results/run_<id>.txt` — the full report of each run (cleaning, splits, per-fold tables, tuning, confusion matrix, feature selection, threshold, hold-out, customer view).
- `models/classifier.joblib`, `models/regressor.joblib` — the trained models with their threshold / log-target setting.
- `results/ATI_Group_17_VersionNN.csv` — the Kaggle submission (`ID`, `repeat_purchase_90d`), next free version number.
- `results/spend_predictions.csv` — the official regression file: exactly `ID`, `repeat_purchase_90d`, `spend_next_90d` for the purchases predicted to return.
- `results/spend_predictions_detailed.csv` — the same rows with the 80% range and three reasons added (see "Predicting for new customers").

The regression model is trained only on customers who actually returned, so `predict` and `client`
apply it only to purchases classified as predicted returns (the others get a predicted expected spend of 0).

## Purchase history in the client and the dashboard

Looking up one customer also shows that customer's past purchases, so the prediction can be judged (`src/history.py`, used by both). The history is built from every purchase row on file for the customer
(`train.csv` and `test.csv`, cleaned like the model inputs, sorted by date, feature columns only, never the labels) and shows the date, gross amount, discount (global + line), payment type and region
of each purchase before the one being scored.

- **Known customer** (earlier purchases on file): a summary (number of purchases, total gross amount and discount, average gap between purchases in days, first and last purchase date) and the purchase list.
  In the terminal the last 10 purchases are listed (`--history all`, `--history N`, `--since YEAR` change that); in the dashboard a choice of *last year / last 3 years / all / custom range*
  (relative to the date of the purchase). The number on file can be smaller than the `prior_purchase_count` of the customer record, which counts purchases outside our files too; the output says so.
- **New customer** (no earlier purchase): one line, "First purchase, no history."
- **High-volume first purchase** (gross amount at or above the quantile `history.high_volume_first_purchase_quantile`, 0.90, of the first-purchase amounts of the training data): the line is followed by
  the details of the purchase (date, amount, discount, payment type, region), how **similar first-time buyers** of the training data behaved (same region **and** same amount quartile: group size, % who
  returned within 90 days, median `spend_next_90d` of those who returned; with fewer than `history.min_similar_group` (30) customers it falls back to the same quartile in any region, then to all first-time
  buyers, and says which group was used) and the model's top reasons (SHAP), shown prominently.

Example (`python main.py client --id 10003146`, a high-volume new customer):

```
  Purchase history of this customer
    First purchase, no history. HIGH-VOLUME first purchase (amount in the top 10% of first purchases, >= 1,695.69 EUR):
      this purchase: 2026-04-14, gross 3,752.06 EUR, discount 732.05 EUR, payment Maybe Tomorrow Payment 2, region Region RG9: ...
      similar first-time buyers in the training data: all first-time buyers in the same amount quartile (Q4), 151 customers  [fallback: ...]
        42.4% returned within 90 days; median spend of those who returned: 766.67 EUR
```

## Explaining the models

`python main.py explain` explains the **saved** models with SHAP and writes the plots to `reports/explain/` (tracked by git, so the report renders on GitHub) and the tables to `reports/explain/summary.md`; `reports/EXPLAINABILITY.md` is the write-up. Add `--config <file>` as for every command. The settings are in the `explain` block of `config.yaml` (background size, number of features shown, seed, the feature groups).

How to read the plots:
- **Scale.** The classifier is explained on the log-odds scale (deployed logistic regression; `exp` = odds multiplier) and the regressor on log1p(spend) (`exp(SHAP value)` = factor on the spend, +0.10 = x1.11). Every local plot states the scale, the resulting probability or spend, and marks the decision threshold (red dashed line).
- **Base value** `E[f(X)]` is the average output over a random sample of 200 training rows; each bar moves the prediction away from it.
- **Beeswarm**: one dot per test purchase; colour = feature value (red high, blue low); position = effect on the output.
- **Groups**: strongly correlated features (rolling windows, prior_* statistics, ...) are summed into six groups defined in `config.yaml` (`explain.groups`, correlation evidence in `summary.md`). Correlated features share the credit, so inside a group read *"in our model the effect is carried by X"*, not *"X matters more than Y"*; compare groups, not single features.
- **Cross-checks** (permutation importance on the hold-out, linear coefficients, LIME) are for comparison only.

In `python main.py client` the three largest reasons for the decision (and, for a predicted returner, for the spend) are printed with the feature value, the direction and the size of the SHAP contribution. In the dashboard, the customer explorer has a "What influenced the model score?" panel (top 5 contributions for the customer's latest purchase) and a **value-weighted predicted spend** column: return probability x the regressor's predicted spend for every row (also predicted non-returners), summed in the totals and available as a top-10 ranking. Dashboard segment labels describe model predictions, and suggested actions are business hypotheses for review. The dashboard states that it does not estimate campaign effectiveness or causal effects. The official outputs (`predict`: Kaggle submission and `spend_predictions.csv`) are unchanged.

## Assessment strategy

The `test.csv` rows are *later* purchases (they start 98 days after the training data ends), and the labels look 90 days ahead. The pipeline therefore validates by date, not by row count (`src/splits.py`):

- Rows are sorted by `purchase_date`. The latest 20% is the internal held-out test.
- Cross-validation is an expanding window with `cv.n_splits` folds: fold *i* trains on all purchases before `cut_i − cv.gap_days` (98 days) and validates on the period after `cut_i`. A fold never trains on purchases whose 90-day label window overlaps its validation period.
- The held-out test gets the same gap: the 98 days before it are dropped from the training side.
- Why we chose this design (`notebooks/preprocessing_and_cross_validation.ipynb`): on the same training part, random stratified and customer-group folds estimated ROC-AUC 0.034-0.036 below the hold-out (they validate on a mix of all years, while the hold-out, like the Kaggle test, is the latest period), the date folds with the 98-day gap came closest (0.011 below), and every design ranked the models the same way. Gaps from 0 to 365 days changed the estimate by less than one fold standard deviation; we kept 98 days because it is the train.csv → test.csv gap and covers the 90-day labels. Fitting the preprocessing outside the folds would leak (only slightly here, because the target encoder cross-fits); our pipeline fits it inside every fold.
- The same folds are used for the Optuna tuning and for the out-of-fold predictions (which set the F1-optimal threshold). `assess` prints the date range and row count of every fold.
- The hold-out was looked at for several decisions (`reports/FIXES_ROUND.md`, `ENSEMBLE_CHECK.md`, `LR_VS_RF.md`, `REGRESSOR_BIAS.md`); most were ties or "keep the default", so it is no longer a one-shot estimate, and the Kaggle test set is the only untouched check (public score 0.812).
- The normal **CV F1 is slightly optimistic**: each model's threshold is the best one on all out-of-fold probabilities, and its F1 is measured on those same folds. Two checks are free of this: the **hold-out F1** (threshold chosen without the hold-out) and the **CV F1 rolling** (fold *k* ≥ 2 is cut at the threshold of folds 1 to *k*−1 only), shown next to the CV F1 in the selection table, the scoreboard and the run report, and never used to choose anything.
  On the same folds 2-5 the difference is small, 0.000 to 0.007 F1 (deployed logistic regression: 0.744 normal, 0.741 rolling; its usual five-fold CV F1 of 0.752 is higher mainly because it includes the easier first fold); hold-out F1 0.783.
- Besides the plain scores, the out-of-fold and held-out predictions are also reported weighted by `1 / (rows of the customer)` and without the 10 biggest customers (`evaluation.top_customers`), because a few customers hold a large share of the rows. Optional training weights `1 / (rows of the customer)` are available with `training.customer_weighting` (on by default, see below).

## Cleaning (summary)

Implemented in `clean_data` and configured in `config.yaml`. We explain the reasons in `notebooks/miguel_eda.ipynb` and `notebooks/data_cleaning.ipynb` (missingness mechanisms, consistency rules, duplicates, multicollinearity, and an ablation of every rule):

- Training data only: exact duplicate rows and rows where every feature is null are dropped (the 10 duplicates are all blank rows, as the cleaning report shows). `test.csv` rows are never dropped.
- `prior_mean_purchase_value` is recomputed as `prior_total_spend / prior_purchase_count` where it is inconsistent (corrupted, 1e9 placeholders or sign-flipped); this uses only the row itself, so it also applies to the test rows.
- Row-wise validity rules (`row_constraints`): `spend_365d` becomes missing if it is a placeholder (≥ 1e8), negative, below `spend_180d` or above `prior_total_spend` (`spend_365d` excludes the current purchase); `prior_max_purchase_value` becomes missing if it exceeds `prior_total_spend`. Applied to train and test.
- Impossible negative values become missing. `random_noise` (a decoy, AUC 0.505) is dropped.
- Missing history values are recovered from exact identities of the same row (`derive_columns`, run last, only fills): `days_since_previous_purchase = tenure − mean gap × (prior purchases − 1)` and the reverse for `prior_mean_gap_days`, `spend_365d = spend_180d` when no purchase fell between 180 and 365 days ago (or `= prior_total_spend` when every prior purchase is in the year), `prior_max_purchase_value = prior_total_spend` with one prior purchase. Each identity holds on every row where it can be checked; it recovers ~500 training and ~70 test values.
- `Total Liquido` and `Total a Pagar` are exact combinations of the other monetary columns and are dropped after feature engineering (the ratios still use them). A further engineered copy, the absolute discount (= `Total Desc_ Global` + `Total Desc_ Linha`), duplicated the raw columns and was removed (the VIF check in `notebooks/data_cleaning.ipynb` found it).
- Our ablation in `notebooks/data_cleaning.ipynb` shows that no cleaning rule changes the score beyond fold noise: we keep the rules because they fix values that are wrong, and the recovery step is the best variant for the tree models.
- `commercial_zone` and `payment_type` are **not** dropped: they are kept as features, and levels unseen in training (21% of test rows are in zones unseen in train) become `"other"`.
- Categoricals: missing values become their own level (`"missing"`) and levels with fewer than 30 training rows are grouped into `"other"` (fitted per fold, inside the pipeline).

## Customer-weighted training

Training is customer-weighted (`training.customer_weighting: true`): each training row gets the weight `1 / (rows of its customer)`, so a few very frequent customers do not dominate the model. Reason: hold-out F1 rises from 0.774 to 0.786 and the customer-weighted ROC-AUC from 0.663 to 0.704.

## Calendar features (cyclical encoding)

The purchase month and the day of the week are circular: December is next to January and Sunday next to Monday, but as the numbers 12 and 1 (or 6 and 0) they look far apart to a model, and for linear models a single number can only express a straight-line effect over the year. With `data.cyclical_dates: true` (default) each is replaced by a pair `purchase_month_sin`, `purchase_month_cos` (angle = 2π · (month − 1) / 12) and `purchase_dayofweek_sin`, `purchase_dayofweek_cos` (2π · weekday / 7), so the two points on the circle are neighbours and a smooth seasonal pattern can be learned with two features. Set it to `false` to get the plain numbers back. The explanations add the SHAP values of a pair and show it as one feature (`purchase_month`, with the month rebuilt from the pair), so the plots and the client output stay readable; the sum is exact because SHAP values are additive.

## How sure are we? Spend intervals (and a revenue range analysis)

The saved regressor carries **conformal intervals** for the spend of a returning customer (`conformal` block of `config.yaml`: 80% level, recency-weighted with a 120-day half-life; `reports/CONFORMAL.md`). The 80% interval is printed by `python main.py client` for a predicted returner, shown in the dashboard customer view
and written as `spend_lower` / `spend_upper` to `results/spend_predictions_detailed.csv` (never to the Kaggle file or the official spend file). An 80% interval means: in about 80 of 100 customers like this one, the real spend is inside. `python main.py evaluate` (section 8) also has a **revenue range** by simulation (10,000 simulated 90-day periods: calibrated return probabilities, past errors, one shared market factor), as an analysis only: it is not in the client or the dashboard. Both choices (recency-weighted intervals, matched error draws) were made on the CV folds; the hold-out is the final check (`reports/CONFORMAL.md`). These blocks are stored when the regressor is trained, so train the regressor (`python main.py train --task regression`, or `python main.py --retrain`) to get them.

## Drift alarm

At train time the classifier stores, for every feature it uses, the decile bin edges and the share of rows per bin of the training data. `python main.py predict` prints the **Population Stability Index** (PSI) of every feature between the training data and the new data (>= 0.1 moderate, >= 0.25 large) and raises the alarm only on the **behaviour features** (`drift.alarm_features`: rates, ratios, recency, rolling windows, the purchase itself); the cumulative history and calendar features are shown separately as expected to grow over time.
It also compares the share of predicted returners with the training return rate; the dashboard has the same check in an expander. `reports/DRIFT.md` has the result for test.csv.

## Two views of the scored customers (dashboard)

**Segment overview** (purchases and customers) shows how the scored records split into four groups by the return decision and the predicted spend. **Ranked list for action** says who to look at first: it ranks the scored customers (each once, latest uploaded purchase) by **value at risk** = (1 - calibrated probability of returning) x predicted spend if returning, and puts each into one of three plain segments:
**Likely to return** (calibrated probability at or above the calibrated decision threshold), **At risk and valuable** (below the threshold and a predicted spend in the top half of the scored customers) and **At risk, low value**
(below the threshold, bottom half). It shows the number of customers and the total value at risk per segment, a sortable table with a one-line explanation of every column, and a CSV download of the "At risk and valuable" list (`src/incentive.py`). The suggested actions in both views are business hypotheses for review: the model does not estimate the effect of an intervention.

## Calibration

The deployed logistic regression is already close to calibrated: a little under-confident in the lower half (purchases scored 0.3-0.5 returned 49-60% of the time on the hold-out). `calibration.method` (`isotonic`, `sigmoid` or `null`) stores a `CalibratedClassifierCV`-based calibrator, fitted on the date-gap out-of-fold probabilities of the training part, next to the classifier. It helps only a little: hold-out Brier score 0.1858 raw, 0.1841 isotonic, 0.1824 sigmoid, and in the cross-fitted CV the Brier score is slightly worse with either. Because it is monotone, calibration does not improve CV F1, so the **decision threshold (0.358) and the Kaggle submission keep using the raw probabilities**. The calibrated probability feeds the dashboard's value-weighted predicted spend and is shown by `client` and the dashboard, always next to the **calibrated threshold** (0.400: the calibrator applied to the raw threshold, stored in the model), so both pairs give the same decision. Isotonic is a step function, so a tiny slope inside the steps (`ProbabilityCalibrator.TIE_BREAK`, 0.01 percentage points at most) keeps the order of the raw probabilities and the comparison exact for every row. Details and reliability plot: `reports/CALIBRATION.md`; reproduce with `python main.py calibration`.

## Final models (automatic selection)

`model` and `regression.model` are `"auto"` in `config.yaml`: `python main.py train` tunes and cross-validates **every** model of the task on the same date-gap folds (as `compare` does), picks the winner with the `selection` rule, then refits and saves only the winner (a model name instead pins that model). With the default rule `one_se` (the one-standard-error rule, Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009, section 7.10; a textbook) the chosen model is the simplest one (`selection.complexity_order`, simplest first) whose CV score is at least the best mean minus its standard error (std / sqrt(number of folds)); `one_std` uses the looser cut-off best mean minus one std, and `best` simply takes the highest CV score. A simpler model is preferred when the data cannot tell the models apart, because it is less likely to be overfitted to the folds.

Because `train` now tunes all five models of both tasks, it takes about 9 minutes (measured: 8.8 min on a laptop). The table of scores, the cut-off and the reason for the choice are printed, saved in the run report (`results/`) and stored in the model bundle. Result for the saved models: **logistic regression** for the classification (CV F1 0.7516 ± 0.0195, CV ROC-AUC 0.7887 ± 0.0189; hold-out F1 0.7834, ROC-AUC 0.7957; threshold 0.3576) and **linear regression** for the spend (CV RMSE 2,130 ± 241 EUR against 2,046 for the best, ridge, so it is within one standard error; hold-out RMSE 2,320, MAE 1,224, R² 0.499).

## Tuning and ensembles: what the evidence says

We tested this in `notebooks/tuning_and_ensembles.ipynb` (same date-gap folds, 30 Optuna trials per model):

- Tuning adds 0.02-0.05 CV ROC-AUC to the tree models (it closes their overfitting gap, train − validation, from ~0.22 to 0.02-0.04) and 0.003 to logistic regression. The best trial is found by trial 28 at the latest, and trials 21-30 add at most 0.0013, so we consider 30 trials enough.
- Every model's tuning chose `select__min_votes = 1`, the lowest allowed value: the models want more features than the `VoteSelector` keeps by default.
- Nested CV shows that the tuned CV score is optimistic by 0.004 (logistic regression) and 0.014 (HistGradientBoosting); the ranking doesn't change (measured on an earlier configuration, 3 Dec).
- We also tested AdaBoost and an oblique random forest in `notebooks/tuning_and_ensembles.ipynb` and did not adopt them (statistically tied with our five models on CV F1, weaker on the hold-out); their code has since been removed from `src/model.py`, so those two cells of the notebook keep their saved results but no longer re-run.
- The random-forest search space from the Week 6 class (fixed 300 trees, `max_features` tuned) and two rate features (`overdue_ratio`, `recent_share`) gave no gain.

## Feature selection: what the evidence says

We tested this in `notebooks/feature_selection.ipynb` (the five models re-tuned with selection off, same folds, trials and seed):

- With vs without the `VoteSelector`: tied. CV F1 changes by at most ±0.001 (every p ≥ 0.86), and CV ROC-AUC by 0.000 to +0.005 without it (p ≥ 0.19). For the average of the four models, removing selection lowers backtest F1 (0.758 → 0.755) and hold-out F1 (0.797 → 0.792). We keep the selector: it keeps about 27 of 51 features at no cost.
- `SelectKBest` (F-test, k = 15) and `SelectFromModel` (RF importance) are 0.003-0.009 F1 behind the `VoteSelector`.
- Stability: at `min_votes = 1`, 17 features are kept in every fold; at 2, only 3; at 3, only 1. So we set `feature_selection.min_votes` to **1** (tuning already chose 1 for every model; this only changes runs with tuning off).
- 20 added pure-noise columns cost 0.004-0.015 AUC without a selector, and the `VoteSelector` gives every one of them 0 votes. We see it as insurance for features we might add later.
- Following a suggestion from our practical teacher, we wrote a custom scaler, `LogRobustScaler` (`preprocessing.scaler: log_robust`), which applies a signed log to the skewed columns before the robust scaling (`notebooks/custom_scaler.ipynb`). It ties with `robust`: CV F1 changes by at most ±0.002 (p ≥ 0.38), but hold-out F1 is lower for all four ensemble models. The 1-99% clipping already removes most of what the log would fix. We keep it as an option; the config stays on `robust`.
- XGBoost with the `gamma` and `reg_alpha` brakes from the Week 8 class: +0.003 CV F1 (p = 0.55), -0.001 backtest F1. We did not add them.

## Averaging the classifiers: the ensemble option

In `notebooks/combining_models.ipynb` we tested the small gains of our earlier notebooks together, against the logistic regression that `auto` deploys:

- Every way of combining the four tuned models (logistic regression, random forest, HistGradientBoosting, XGBoost) beats the single logistic regression in the folds, the backtest and the hold-out. The F1 gains aren't significant on 5 folds, but they agree everywhere.
- The variant we chose: the plain mean of the four models' probabilities, with ordinal encoding for the three tree models. CV ROC-AUC goes from 0.788 to 0.794 (p = 0.016), backtest F1 from 0.752 to 0.757, hold-out F1 from 0.794 to 0.801, and the F1 spread across folds drops from 0.024 to 0.017. Rank averaging ties with it; stacking gives the random forest a negative weight and is no better.
- It is available as `model: "ensemble"` (config block `ensemble`; `src/model.py` `MeanEnsemble`).

**Outcome: tested, not adopted.** The gains above used a threshold chosen on the out-of-fold and hold-out probabilities pooled, so the hold-out was not an independent check. We repeated the comparison against the deployed model with thresholds from out-of-fold probabilities only (`reports/ENSEMBLE_CHECK.md`): on 5 folds, against the random forest deployed at the time, CV F1 +0.002 (paired p = 0.42); on 10 folds, against the logistic regression, CV F1 +0.005 (p = 0.25), hold-out F1 0.794 vs 0.780. Neither gain is significant on F1, so the single model stays (`ensemble.pool_holdout_threshold` is `false`).

## The spend regressor: what carries over from the classifier

Following the Week 9 class (change one thing about the problem and see which assumptions break), in `notebooks/spend_regression.ipynb` we tuned every regressor as `train` tunes it, then made one change at a time against its tuned baseline. Our reports `reports/REGRESSOR_BIAS.md` and `reports/EXPECTED_SPEND.md` cover the log target, the bias corrections and how the spend is combined with the classifier.

- **Customer weighting doesn't carry over:** it worsens every regressor (CV RMSE +160 to +1,240 EUR). It shrinks the frequent customers, who are the big spenders, while RMSE in EUR is dominated by them. Our regressor correctly has it off.
- **Feature selection carries over:** on is better than off for every regressor. The best `min_votes` depends on the model and tuning chooses it; `min_votes` 2 stays the regression default.
- **Ordinal encoding for trees doesn't carry over:** CV RMSE is worse for all four tree models (not significant).
- **Trees vs linear:** tied in the CV, but every tree model is about 400 EUR worse on the hold-out (RMSE 2,690-2,750 against 2,320). Spending grows over time, and a tree can't predict beyond what it saw in training, while a linear model extrapolates. So linear regression, which `auto` picks, is the right choice.
- **Ridge (a new candidate we added):** CV RMSE 2,046 against 2,127 EUR (p = 0.40) and a better ranking in every fold, but tied on the hold-out. The one-standard-error rule still picks linear regression, so it changes nothing deployed.
- **Averaging regressors:** linear + Ridge is the best on the hold-out (RMSE 2,302), but the gain over linear alone is small (p = 0.24). Averaging in tree models costs about 260 EUR on the hold-out, so we did not add an ensemble option for the regressor.
- **Ranking for prioritising big spenders:** every regressor puts 54-56% of the hold-out's real spend in its top 20% of customers (Spearman 0.66-0.70), so the choice of regressor matters little for that use.

## Missing values: what the evidence says

Following the Week 10 class, we made the numeric imputer a setting (`preprocessing.numeric_strategy`: `median`, `mean`, `knn`, `iterative` = MICE, `random_forest` = missForest) and tested it in `notebooks/missing_values.ipynb`:

- **Most of our gaps are structural.** For the history columns, 94-100% of the gaps sit on customers with fewer than three earlier purchases: a first purchase has no "days since the previous one", so there is no true value to guess. These gaps carry strong signal (return rate 0.33-0.38 when missing, 0.58-0.71 when present). Deleting the rows with a gap would remove half of the training data, and a deployed model can't delete a purchase anyway.
- **The label trap is large on our data:** filling the gaps with the mean of the same class raises CV ROC-AUC from 0.788 to 0.840 (logistic regression) and from 0.784 to 0.946 (HistGradientBoosting). Our imputers learn only from the features, inside each fold.
- **missForest guesses hidden values best** (22-78% of the median's error), **but no imputer improves the models**: every difference is non-significant (p ≥ 0.62), and the median gives the best hold-out F1 for both classifiers. Multiple imputation (five MICE datasets, five models averaged) gives nothing either. The useful information is that the value is missing, which the models already get from `prior_purchase_count`. **We keep the median.**

## Predicting for new customers

`predict`, `client` and the dashboard **load the saved models and never retrain** them.

**What the input must look like**

- One row per purchase, with the columns of `data/Project_data/test.csv`. The two target columns are not needed.
- `customer_id` links the purchase to the customer table and to the purchase history. A customer who is not on file is treated as new.
- Extra columns are ignored.
- Text in a numeric column (`"?"`, `"n/a"`, an empty string) becomes a missing value, which the saved pipeline fills. Categories never seen in training are handled by the encoder.
- A column that is absent: `predict` stops and names it; `client` and the dashboard treat it as missing values (the dashboard lists it in a warning). The fewer values you give, the less the prediction means.

**Commands**

| You want | Command | What comes out |
|---|---|---|
| the whole test set | `python main.py predict` | `results/ATI_Group_17_VersionNN.csv` (`ID`, `repeat_purchase_90d`), `results/spend_predictions.csv` (predicted returners: `ID`, `repeat_purchase_90d`, `spend_next_90d`), `results/spend_predictions_detailed.csv` (the same plus the 80% range `spend_lower` / `spend_upper` and `reason_1` to `reason_3`), and the drift table in the terminal |
| one purchase of `test.csv` | `python main.py client --id 10000006` | probability, decision, spend with its 80% range, purchase history and main reasons, printed |
| your own purchase(s) | `python main.py client --file data/new_purchase_example.csv` (an example file; use your own with the columns of `test.csv`) or `--json '{...}'` (quoting: see above) | the same, for each row |
| a whole file, on screen | `python main.py dashboard`, then upload the CSV | predictions for every row, segment overview, ranked list for action, drift check and CSV downloads |

`reason_1`, `reason_2` and `reason_3` in `spend_predictions_detailed.csv` are the three largest SHAP contributions of the classifier for that purchase, largest first, written as for example `purchase_count_365d (+0.12 log-odds)`: a positive number raised the score of returning and a negative one lowered it (`exp` of it multiplies the odds). They describe what the model used, not what causes a customer to return. The Kaggle submission keeps exactly the two columns `ID` and `repeat_purchase_90d`, and the official spend file exactly the three columns of the brief.

To run `predict` on another file, copy `config.yaml`, point `data.test_path`, `output.spend_predictions` and `output.spend_predictions_detailed` of the copy to your files and run `python main.py predict --config <copy>`. Use `predict` for this, not `python main.py` alone, which would retrain because the `data` section changed.

Every row that goes in gets one prediction out, duplicates included (`notebooks/predicting_new_purchases.ipynb`, `tests/test_new_data.py`). The library versions are saved in each model, and loading a model warns when the installed versions differ.

## Threshold, metrics and robustness: what the evidence says

We tested this in `notebooks/metrics_and_threshold.ipynb` (tuned models; each threshold rule is backtested over time: it sees only earlier folds and is scored on the next period, then on the hold-out):

- A tuned F1 threshold is worth 0.02-0.05 F1 over a fixed 0.5, more than the difference between any two tuned models. No tuned rule (all folds, last 2 folds, plateau centre, prior shift to the latest rate) was reliably better than using all out-of-fold probabilities; the "recent" rules follow the last CV fold, which has the lowest return rate (0.50), and lose on the hold-out (0.60). The threshold therefore comes from all out-of-fold probabilities (the unused "recent" option has been removed).
- At the time of the notebook `class_weight="balanced"` was slightly better; a later re-test with the full automatic selection found no significant difference, so **no class weights are used now** (`reports/FIXES_ROUND.md`, A3). Tuning on average precision instead of ROC-AUC gives nothing; moving the CV cuts by ±45 days changes the estimates by ≤ 0.008 and not the ranking.
- Averaging the probabilities of the four strongest tuned models (logistic regression, random forest, HistGradientBoosting, XGBoost) ties for the best F1 and is the least sensitive to the threshold rule. We followed this up in `notebooks/combining_models.ipynb` (see the ensemble option above).
- The deployed classifier predicts 72% of the Kaggle test purchases to return (56% of the training purchases did).

## Nested cross-validation (optional)

We ran nested CV as an extra check only (it does not change how the final model is chosen or trained): the normal CV score of a tuned model is slightly optimistic (0.004-0.014, measured on an earlier configuration, 3 Dec).

Switch it on in `config.yaml` (`nested_cv.enabled: true`, with its own `n_trials`) and run `python main.py assess --model <name>` (one model) or `python main.py compare` (several, with the nested vs normal ranking). It does nothing when disabled.

- **What we did:** the tuning was repeated inside every outer date-gap fold, on the outer-training rows only, with the same splitter, `gap_days` and pipeline as the normal run. Folds with fewer than `min_inner_train_rows` (300) training rows or a single class use fewer inner splits (printed; the small first fold may be scored untuned).
- **Time:** about 260 model fits per model with the default 15 trials and 5 folds, roughly 10–20 minutes for three models on a laptop (`tuning.n_jobs` runs the tuning folds in parallel; RF / XGBoost / LightGBM already use all cores themselves).
- **Output:** in the run report, per model: the outer folds (rows, date ranges, inner splits, scores and chosen hyperparameters) and a summary:
  - `outer_mean` / `outer_std`: the honest score (mean ± std over the outer folds) and `rank_outer` the ranking by it.
  - `inner_mean`: the best tuning score found inside the outer folds; `optimism` = inner − outer on the tuned folds. A positive value means tuning over-promises. Note the inner folds cover older periods and smaller training sets than the outer folds, so a negative value does not mean there is no optimism, it mostly reflects that difference.
  - `normal_cv` / `rank_normal`: the score and rank from the normal CV, and the run says whether the ranking of the models survives.

## Evaluation metric

The pipeline works in two stages, with a different metric in each:

1. **Tuning (Optuna) on ROC-AUC** (`cv.selection_metric`). ROC-AUC is threshold-free, has low variance and measures ranking quality, so it is a stable target to search hyperparameters on; F1 jumps with the cut-off and with a handful of rows, which makes it a noisy objective for 30 trials.
2. **Model choice and threshold on F1**, the Kaggle metric (`selection.metric: "f1"`, default). Each tuned model gets its F1-optimal threshold from the out-of-fold predictions (all out-of-fold probabilities), and is scored by its CV F1 at that threshold. The `one_se` rule then picks the simplest model within one standard error of the best CV F1 (the std of the fold F1 scores). `selection.metric: "roc_auc"` restores the choice by ROC-AUC. The selection table in the run report shows CV ROC-AUC and CV F1 (mean ± std) of every model.

Why two stages: the F1-optimal decision rule for a classifier is a threshold on the predicted probability (Lipton, Elkan & Naryanaswamy, 2014, *Optimal Thresholding of Classifiers to Maximize F1 Measure*, ECML PKDD), so the work splits into learning a good score (ranking quality, best measured by ROC-AUC) and then choosing the cut-off that maximises F1. The final choice between models still uses F1, because it is the score that is submitted and a model with the best ranking is not always the one with the best F1 at its own threshold.

**F1 floor.** About 56% of the purchases return, so always predicting "will return" already scores F1 0.710 in cross-validation (0.753 on the hold-out), and the ROC-AUC of that no-model baseline is 0.5. An F1 only means something relative to this floor: the models gain about 0.04 F1 over it in CV. The floor is reported with every run.

Average precision, F1, balanced accuracy and accuracy are reported alongside for completeness.

**Regression** (`spend_next_90d`) is evaluated with **RMSE, MAE and R² in EUR**, on the held-out customers who actually returned. The target is heavily right-skewed, so the regressor trains on `log1p(spend)`; models are compared and selected by RMSE in EUR (a custom scorer applies `expm1` to the predictions), and the final metrics are reported back on the original EUR scale.

## Configuration

Everything is driven by `config.yaml`. The sections:

| Section | What it sets |
|---|---|
| `data` | paths, `target`, `drop_columns`, `non_negative_columns`, the optional `clientes.csv` join |
| `preprocessing` | encoder (`target` / `onehot` / `ordinal` / `count`) and scaler (`robust` / `standard` / `minmax` / `none`), imputation strategies, rare-level grouping, winsorize percentiles (1–99%); the choice is tested in `notebooks/preprocessing_and_cross_validation.ipynb` |
| `feature_engineering` | the row-wise features (ratio / product / indicator) |
| `feature_selection` | `VoteSelector` (min votes of RF + GBM + L1) |
| `cv` | temporal folds, classification metrics, tuning metric (`selection_metric`: `roc_auc`) |
| `model` / `models` | the classifier `train` deploys (`auto` or a name), and the list of classifiers (name, class, params) |
| `selection` | the automatic choice: rule (`one_se` / `one_std` / `best`) and the complexity order |
| `tuning` | Optuna trials, Pipeline cache, per-model search spaces |
| `training` / `evaluation` | customer-weighted training; customer-weighted evaluation (top customers) |
| `nested_cv` | optional honest estimate of tune-then-refit |
| `regression` | the regressor in use (`regression.model`), the regressors, metrics (`neg_rmse_eur` / `neg_mae_eur` / `r2_eur`), its own preprocessing, feature selection + tuning |
| `output` | results folder, scoreboard, saved model paths, spend predictions file, submission prefix |

To try another model for one run, pass `--model <name>`; to pin the one used for deployment instead of the automatic choice, set `model` / `regression.model` to its name; the rule (`one_se`, ...) and the classification choice metric (`metric`: `f1` or `roc_auc`) are set under `selection`. To add an algorithm, register its class in `_MODELS` (`src/model.py`) and add it to `models` / `regression.models` (with a search space under `tuning`). To change the evaluation, edit `cv.metrics` / `cv.selection_metric` (the tuning metric) or `regression.metrics` / `regression.selection_metric`.

## Known limitations

- `client` uses the history columns as given (`prior_purchase_count`, `spend_365d`, ...). It does not build them from the customer's past purchases; anything not given is treated as missing.
- The fresh-clone check of the pipeline was run on a Mac; the Windows commands above have not been run on a Windows machine.
