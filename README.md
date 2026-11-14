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

## Run the pipeline

Install the packages in `requirements.txt`, then run either task:

```bash
python main.py --task classification   # repeat_purchase_90d (default)
python main.py --task regression       # spend_next_90d (returners only)
```

Each task runs end-to-end: load → clean → join customer features → feature engineering → tune every model → cross-validate → compare → evaluate the best on the held-out test set → refit on all data. Results go to `results/` and the best model to `models/`.

- **Classification** (`repeat_purchase_90d`, ROC-AUC): writes the versioned Kaggle submission `results/ATI_Group_17_VersionNN.csv`, the full report to `results/test_report.txt`, and `models/best_model.joblib`.
- **Regression** (`spend_next_90d`, RMSE/MAE/R² in EUR): trains only on customers who actually returned, on `log1p(spend)`; writes `results/regression_report.txt` and `models/best_regressor.joblib`.

## Assessment strategy

The `test.csv` rows are *later* purchases (they start 98 days after the training data ends), and the labels look 90 days ahead. The pipeline therefore validates by date, not by row count (`src/splits.py`):

- Rows are sorted by `purchase_date`. The latest 20% is the internal held-out test.
- Cross-validation is an expanding window with `cv.n_splits` folds: fold *i* trains on all purchases before `cut_i − cv.gap_days` (98 days) and validates on the period after `cut_i`. A fold never trains on purchases whose 90-day label window overlaps its validation period.
- The held-out test gets the same gap: the 98 days before it are dropped from the training side.
- The same folds are used for the Optuna tuning and for the out-of-fold predictions (which set the F1-optimal threshold). `main.py` prints the date range and row count of every fold.
- Besides the plain scores, the out-of-fold and held-out predictions are also reported weighted by `1 / (rows of the customer)` and without the 10 biggest customers (`evaluation.top_customers`), because a few customers hold a large share of the rows. Optional training weights `1 / (rows of the customer)` are available with `training.customer_weighting` (off by default: no clear gain in CV).

## Cleaning (summary)

Implemented in `clean_data` and configured in `config.yaml`; rationale in `eda.ipynb`:

- Training data only: exact duplicate rows and rows where every feature is null are dropped (the 10 duplicates found are all blank rows). `test.csv` rows are never dropped.
- `prior_mean_purchase_value` is recomputed as `prior_total_spend / prior_purchase_count` where it is inconsistent (corrupted, 1e9 placeholders or sign-flipped); this uses only the row itself, so it also applies to the test rows.
- Row-wise validity rules (`row_constraints`): `spend_365d` becomes missing if it is a placeholder (≥ 1e8), negative, below `spend_180d` or above `prior_total_spend` + the current purchase; `prior_max_purchase_value` becomes missing if it exceeds `prior_total_spend`. Applied to train and test.
- Impossible negative values become missing. `random_noise` (a decoy, AUC 0.505) is dropped.
- `Total Liquido` and `Total a Pagar` are exact combinations of the other monetary columns and are dropped after feature engineering (the ratios still use them). `commercial_zone` (21% of test rows are in zones unseen in train) and `payment_type` are dropped too.
- Categoricals: missing values become their own level (`"missing"`) and levels with fewer than 30 training rows are grouped into `"other"` (fitted per fold, inside the pipeline).

## Nested cross-validation (optional)

The normal CV scores a model whose hyperparameters were tuned on those same folds, so it is slightly optimistic. Nested CV estimates the honest score of "tune with Optuna, then refit", per model. It is only an extra evaluation: it does not change how the final model is chosen or trained.

Switch it on in `config.yaml` (`nested_cv.enabled: true`; the models and `n_trials` are set there too) and run `python main.py`. It runs after the normal comparison and does nothing when disabled.

- **How:** for every outer date-gap fold (the normal CV folds), inner date-gap folds (same splitter and `gap_days`) are built from the outer-training rows only; Optuna tunes on them, the best pipeline is refit on the outer-training rows and scored on the outer-validation rows. It uses exactly the same pipeline as the normal run. If an inner fold would have fewer than `min_inner_train_rows` (300) training rows or a single class, fewer inner splits are used for that outer fold (the first, small outer fold may get none and is then scored untuned); this is printed.
- **Time:** about 260 model fits per model with the default 15 trials and 5 folds, roughly 10–20 minutes in total for the three default models on a laptop (`tuning.n_jobs` runs the tuning folds in parallel; RF / XGBoost / LightGBM already use all cores themselves).
- **Output:** a table per model, printed and saved to `results/nested_cv.csv` (per outer fold details, i.e. rows, date ranges, inner splits, scores and chosen hyperparameters, in `results/nested_cv_folds.csv`):
  - `outer_mean` / `outer_std`: the honest score (mean ± std over the outer folds) and `rank_outer` the ranking by it.
  - `inner_mean`: the best tuning score found inside the outer folds; `optimism` = inner − outer on the tuned folds. A positive value means tuning over-promises. Note the inner folds cover older periods and smaller training sets than the outer folds, so a negative value does not mean there is no optimism, it mostly reflects that difference.
  - `normal_cv` / `rank_normal`: the score and rank from the normal CV, and the run says whether the ranking of the models survives.

## Evaluation metric

The classifier is selected and scored with **ROC-AUC**. The positive class (`repeat_purchase_90d = 1`) is only slightly imbalanced (~56%), but ROC-AUC is preferred over accuracy because:

- It measures ranking quality across every decision threshold, so it does not depend on an arbitrary cut-off.
- It is stable under class imbalance and lets us compare models with different operating points.
- It matches the final client interface, which reports a "probability of returning" rather than a hard label.

ROC-AUC is reported alongside average precision (PR-AUC, informative when the positive class is rare), F1, balanced accuracy and accuracy for completeness.

**Regression** (`spend_next_90d`) is evaluated with **RMSE, MAE and R² in EUR**, on the held-out customers who actually returned. The target is heavily right-skewed, so the regressor trains on `log1p(spend)`; models are compared and selected by RMSE in EUR (a custom scorer applies `expm1` to the predictions), and the final metrics are reported back on the original EUR scale.

## Missing history flags and log transform (optional, per task)

- `history_flags` adds `no_prior_purchase` (count = 0), `no_prior_gap` (count < 2) and `no_prior_gap_std` (count < 3), derived from `prior_purchase_count` (not from `isna`, so data errors are not mixed in). `history_flags.enabled` is the default for both tasks; `regression.history_flags.enabled` overrides it.
- `preprocessing.log_columns` applies log1p (clipped at 0) to the listed numeric columns inside the pipeline (impute → log → winsorize → scale); `regression.preprocessing` can override it. `log_candidates` holds the proposed list (money, counts, day columns).
- Compared with date-gap CV, tuning off, all models, exact fill of `prior_mean_purchase_value` always on: **no variant is kept** (flags and log transform are off for both tasks). Classification: logistic regression, the best model, scores 0.7831 (baseline), 0.7821 (flags), 0.7759 (log), 0.7766 (both); the tree gains from the flags seen before the exact fill (+0.006 to +0.013) did not survive it, so they were noise from the feature selection. Regression: the flags move the best model's CV RMSE from 2225 to 2207 EUR, far inside the fold std (≈ 260), and the log transform lowers the hold-out R² from 0.50 to 0.27–0.28.
- The log transform changes tree models only through feature selection: with `feature_selection` off, random forest / HGB / XGBoost scores are identical with and without it. The L1 voter sees the scaled features and votes differently.

## Customer past repeat rate (optional, classification only)

`features.customer_repeat_rate` adds `customer_repeat_rate = (returns + m * g) / (known_purchases + m)` (how often the customer came back within 90 days after earlier purchases, shrunk towards the overall rate `g`) and `known_purchases`. It is the first pipeline step, so it is fitted per fold: training rows only see the same customer's training rows dated at least 90 days earlier; validation/hold-out/Kaggle rows only look up a table frozen from all training rows (unknown customers get `g` and 0). `tests/test_customer_repeat_rate.py` checks this (`python -m tests.test_customer_repeat_rate`).

Result (date-gap CV, tuning off): off 0.7831, m = 2 0.7832, m = 5 0.7844, m = 10 0.7827 CV ROC-AUC for logistic regression, but the customer-weighted ROC-AUC falls from 0.664 to 0.650–0.655 and the F1 weighted by customer from 0.447 to 0.42–0.43, and the trees do not improve consistently. It is **off**.

## Configuration

Everything is driven by `config.yaml`. The sections:

| Section | What it sets |
|---|---|
| `data` | paths, `target`, `drop_columns`, `non_negative_columns`, the optional `clientes.csv` join |
| `preprocessing` | imputation strategies, winsorize percentiles (1–99%) |
| `feature_engineering` | the row-wise features (ratio / product / indicator) |
| `feature_selection` | `VoteSelector` (min votes of RF + GBM + L1) |
| `cv` | temporal folds, classification metrics, selection metric (`roc_auc`) |
| `models` | the classifiers (name, class, params) |
| `tuning` | Optuna trials + per-model search spaces |
| `regression` | the regressors, metrics (`neg_rmse_eur` / `neg_mae_eur` / `r2_eur`), its own feature selection + tuning |
| `output` | `results_dir`, `model_dir`, submission prefix |

To swap a model, edit `models` (classification) or `regression.models` (regression) — `class` must match one registered in `src/model.py`. To change the evaluation, edit `cv.metrics` / `cv.selection_metric` or `regression.metrics` / `regression.selection_metric`.

## What to do next

The full step-by-step plan for the project is in [`CHECKLIST.md`](CHECKLIST.md).
