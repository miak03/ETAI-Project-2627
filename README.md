# ETAI-Project-2627
Everything & Then Some. Will They Return, and How Much Will They Spend?

Using only information available at the time of a purchase, predict (1) whether the customer will
purchase again within 90 days and (2) how much they will spend in that period.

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
| `train.csv` | 6,534 historical purchase occasions, with both targets (`repeat_purchase_90d`, `spend_next_90d`). |
| `test.csv` | 986 later purchase occasions with the same predictors but no targets. |
| `clientes.csv` | Optional customer-level table, joined on `customer_id`. |
| `sample_submission.csv` | Required Kaggle submission structure: `ID`, `repeat_purchase_90d`. |

**Targets** (only in `train.csv`):
- `repeat_purchase_90d` — 1 if the customer purchases again within 90 days, 0 otherwise (classification).
- `spend_next_90d` — total amount (EUR) the customer spends in later purchases within 90 days (regression). Never used as a classification feature.

## Pipeline

One entry point, `main.py`, with a command for each step. Every choice lives in `config.yaml`.

1. **Cleaning** (`clean_data`): row-wise validity rules; drops `random_noise` (a decoy) and `document_series` (a time proxy).
2. **Features:** `clientes.csv` joined on `customer_id`, 12 row-wise engineered features, cyclical month/weekday.
3. **Preprocessing** inside the pipeline (refit on every fold): median imputation, 1-99% winsorizing, robust scaling, rare levels grouped, target encoding.
4. **Feature selection:** `VoteSelector` (random forest + gradient boosting + L1 vote).
5. **Five tuned classifiers / six tuned regressors** (Optuna) on expanding-window date folds with a 98-day gap.
6. **One-standard-error selection** (the simplest model within one standard error of the best): logistic regression for classification, linear regression for the spend.
7. **Threshold** that maximises F1 on the out-of-fold probabilities.
8. **Refit** of the winner on all training rows; **predict** writes the Kaggle submission and the spend predictions.

| Final models | Cross-validation | Hold-out (latest 20%) |
|---|---|---|
| **Classifier: logistic regression** | F1 0.752 ± 0.020, ROC-AUC 0.789 | F1 0.783, ROC-AUC 0.796 |
| **Regressor: linear regression** on `log1p(spend)` | RMSE 2,130 ± 241 EUR | RMSE 2,320 EUR, MAE 1,224 EUR, R² 0.499 |

Kaggle score of the submitted file: **0.812**.

## Project structure

| Path | What it does |
|---|---|
| `main.py` | Single entry point: no command = train (if the models are missing) + predict; commands below. |
| `config.yaml` | Every setting of the pipeline. |
| `src/commands/train.py` | Assesses all models, picks the winner with the `selection` rule, refits and saves it. |
| `src/commands/predict.py` | Loads the saved models (never retrains) and writes the Kaggle submission + spend predictions. |
| `src/commands/client.py` | For one new purchase: probability, decision, expected spend and the top SHAP reasons. |
| `src/commands/explain.py`, `src/explain_report.py` | SHAP plots and cross-checks for both saved models. |
| `src/explain.py` | SHAP on the model step of a saved pipeline (shared by `explain` and `client`). |
| `src/data.py` | Loading, joining `clientes.csv`, building the model inputs. |
| `src/preprocessing.py` | Cleaning rules and the learned preprocessing inside the pipeline. |
| `src/features.py` | Row-wise engineered features and date features. |
| `src/splits.py` | Date-gap folds and hold-out. |
| `src/model.py` | Model registry, `VoteSelector`, `build_pipeline`. |
| `src/tuning.py` | Optuna tuning. |
| `src/metrics.py` | Scorers, cross-validation with out-of-fold predictions, F1 threshold, reports. |
| `src/selection.py` | Automatic model choice (one-standard-error rule). |
| `src/experiment.py` | The steps the commands share: set up a task, assess a model, refit it. |
| `src/predict.py` | Prediction with the saved models. |
| `src/results.py` | Saving models, run reports and the versioned submission. |
| `notebooks/` | Exploration and decision notebooks. |
| `reports/` | Write-ups of the decisions, in reading order in `reports/README.md`. |

## Run

Python 3.14 (the pinned packages need at least 3.12; only 3.14 is tested). The versions in
`requirements.txt` are exact, so the saved models load with the libraries they were trained with.
Create a virtual environment and install the requirements once, from the repository root.

**Mac / Linux**
```bash
python3.14 -m venv venv          # or python3, if `python3 --version` says 3.14
source venv/bin/activate
pip install -r requirements.txt
```

On a Mac, XGBoost and LightGBM also need OpenMP: `brew install libomp`.

**Windows (PowerShell or cmd)**
```bash
py -3.14 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If `py` is not available use `python -m venv venv` (check `python --version` first). If PowerShell
refuses to run the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that
window and activate again.

Then, with the environment active:

```bash
python main.py                 # train (if the models are missing) and predict
python main.py --retrain       # train both tasks from scratch (~9 min), then predict
python main.py train           # assess all models, pick the winner, save it (~9 min)
python main.py predict         # Kaggle submission + spend predictions for test.csv
python main.py client --id 10000006          # one purchase from test.csv
python main.py client --file new_purchase.csv
python main.py client --json '{"customer_id": 519184, "Total Bruto": 582.05}'
python main.py explain         # SHAP plots for both models -> reports/explain/
```

Every command accepts `--config <file>` (default `config.yaml`). `predict`, `client` and `explain`
load the saved models and never retrain; `train` and `--retrain` write them.

Tests: `pytest -q`.

Outputs:
- `models/classifier.joblib`, `models/regressor.joblib` — the trained models (gitignored; created by `train`).
- `results/ATI_Group_17_VersionNN.csv` — the Kaggle submission (`ID`, `repeat_purchase_90d`).
- `results/spend_predictions.csv` — `ID`, `repeat_purchase_90d`, `spend_next_90d` for the predicted returners.
- `results/runs.csv` — the scoreboard (one row per assessed model).

The regression model is trained only on customers who actually returned, so `predict` and `client`
apply it only to purchases classified as predicted returns; the others get a predicted expected
spend of 0.

## Assessment strategy

The `test.csv` rows are later purchases (they start 98 days after the training data ends) and the
labels look 90 days ahead, so the pipeline validates by date, not by row count (`src/splits.py`):

- Rows are sorted by `purchase_date`; the latest 20% is the internal held-out test.
- Cross-validation is an expanding window with a 98-day gap between training and validation, so a
  fold never trains on purchases whose 90-day label window overlaps its validation period.
- The same folds are used for the Optuna tuning and for the out-of-fold predictions (which set the
  F1-optimal threshold).

## Evaluation metric

Two stages:

1. **Tuning (Optuna) on ROC-AUC** (`cv.selection_metric`): threshold-free, low variance, a stable
   target to search hyperparameters on.
2. **Model choice and threshold on F1** (the Kaggle metric). Each tuned model gets its F1-optimal
   threshold from the out-of-fold predictions; the one-standard-error rule picks the simplest model
   within one standard error of the best CV F1.

**F1 floor.** About 56% of purchases return, so always predicting "will return" already scores F1
0.710 in cross-validation (0.753 on the hold-out). The models gain about 0.04 F1 over this floor;
the floor is reported with every run.

**Regression** is evaluated with RMSE, MAE and R² in EUR, on the held-out customers who actually
returned. The target is right-skewed, so the regressor trains on `log1p(spend)`; models are compared
and selected by RMSE in EUR, and the final metrics are reported back on the EUR scale.

## Configuration

Everything is driven by `config.yaml`:

| Section | What it sets |
|---|---|
| `data` | paths, target, drop columns, the `clientes.csv` join. |
| `preprocessing` | rare-level grouping, winsorize percentiles (1–99%), categorical fill. |
| `feature_engineering` | the row-wise features. |
| `feature_selection` | `VoteSelector` (min votes of RF + GBM + L1). |
| `cv` | temporal folds, metrics, tuning metric. |
| `model` / `models` | the classifier `train` deploys and the list of classifiers. |
| `selection` | the automatic choice (one-standard-error rule, complexity order). |
| `tuning` | Optuna trials and per-model search spaces. |
| `training` / `evaluation` | customer-weighted training; customer-weighted evaluation. |
| `regression` | the regressor, its models, metrics and tuning. |
| `output` | results folder, saved-model paths, submission prefix. |

To pin the model used for deployment, set `model` / `regression.model` to a name instead of
`"auto"`. To add an algorithm, register its class in `_MODELS` (`src/model.py`) and add it to
`models` / `regression.models` (with a search space under `tuning`).
