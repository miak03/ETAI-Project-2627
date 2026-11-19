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

Install the packages in `requirements.txt`, then:

```bash
python main.py                          # deploy (see below)
python main.py --task classification    # train only the classifier (experiments)
python main.py --task regression        # train only the regressor (experiments)
```

### Deploy (`python main.py`)

The default run is the deploy flow:

1. Check the batch data (`data/Project_data/test.csv`) and the saved models (`models/best_model.joblib`, `models/best_regressor.joblib`, `results/threshold.txt`).
2. If all of them are present → load the models and predict.
3. If the models are missing → run the full training pipeline (classification + regression), save them, then predict.

Prediction writes:

- `results/deploy_results.csv` — `ID`, `repeat_purchase_90d` (who returns / who doesn't) and `spend_next_90d` (expected spend for the returners, 0 for the others).
- `results/ATI_Group_17_VersionNN.csv` — the versioned Kaggle submission (`ID`, `repeat_purchase_90d`).

### Train a single task (experiments)

```bash
python main.py --task classification   # repeat_purchase_90d
python main.py --task regression       # spend_next_90d (returners only)
```

Each task runs end-to-end: load → clean → join customer features → feature engineering → tune every model → cross-validate → compare → evaluate the best on the held-out test set → refit on all data → save the model.

- **Classification** (`repeat_purchase_90d`, ROC-AUC): saves `models/best_model.joblib`, its F1-optimal threshold to `results/threshold.txt`, and the full report to `results/test_report.txt`.
- **Regression** (`spend_next_90d`, RMSE/MAE/R² in EUR): trains only on customers who actually returned, on `log1p(spend)`; saves `models/best_regressor.joblib` and writes `results/regression_report.txt`.

## Assessment strategy

The `test.csv` rows are *later* purchases, so the pipeline respects temporal order: rows are sorted by `purchase_date`, the latest 20% is held out as the test set, and cross-validation uses `TimeSeriesSplit` (no shuffling). This keeps the evaluation honest under any behaviour drift over time.

## Evaluation metric

The classifier is selected and scored with **ROC-AUC**. The positive class (`repeat_purchase_90d = 1`) is only slightly imbalanced (~56%), but ROC-AUC is preferred over accuracy because:

- It measures ranking quality across every decision threshold, so it does not depend on an arbitrary cut-off.
- It is stable under class imbalance and lets us compare models with different operating points.
- It matches the final client interface, which reports a "probability of returning" rather than a hard label.

ROC-AUC is reported alongside average precision (PR-AUC, informative when the positive class is rare), F1, balanced accuracy and accuracy for completeness.

**Regression** (`spend_next_90d`) is evaluated with **RMSE, MAE and R² in EUR**, on the held-out customers who actually returned. The target is heavily right-skewed, so the regressor trains on `log1p(spend)`; models are compared and selected by RMSE in EUR (a custom scorer applies `expm1` to the predictions), and the final metrics are reported back on the original EUR scale.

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
