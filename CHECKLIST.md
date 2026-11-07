# Step-by-step plan

> Working checklist for the ETAI group project (Group 17). Tracks what still needs to be done; the grading breakdown (out of 20) is at the bottom.

Legend: ✅ done · 🟡 started / partial · ⬜ not started

## Current status (summary)

- ✅ Repo scaffold: `src/` modules, `data/`, `main.py`, `config.yaml`, `requirements.txt`.
- ✅ Data loading + feature/target split + stratified train/test split (`src/data.py`, `src/preprocessing.py`).
- 🟡 `eda.ipynb` — first-pass EDA only (shape, dtypes, target, some numeric features).
- ⬜ Everything else: cleaning, classification, regression, deployment, explainability, submission.

## Phase 0 — Repo setup
- ✅ Confirm the GitHub repo structure (`src/` modules + `data/` + `config.yaml` in place).
- 🟡 `config.yaml` with every choice — exists, but missing `model.type`, `cv`, `tuning`, encoder/scaler/imputation.
- 🟡 `requirements.txt` (or `pyproject`) with all pinned dependencies — exists, but missing `xgboost`/`catboost`/`shap`/`category_encoders`/etc.
- ⬜ Decide the model-assessment strategy up front: train/validation/test split + cross-validation, **respecting the temporal order** (test rows are later purchases — do not shuffle blindly).

## Phase 1 — Exploration & cleaning (3 points)
- 🟡 EDA: distributions, missing values, duplicates, invalid values, outliers — first pass done in `eda.ipynb`.
- ⬜ Fix data errors (impossible values, duplicates, inconsistencies).
- ⬜ Document every cleaning decision with its rationale (graded: "meaningful insights, clear steps and rationale").
- ⬜ Assess `random_noise` (signal or noise?) — currently dropped in `config.yaml` without analysis.

## Phase 2 — Classification pipeline (`repeat_purchase_90d`) — 5 points
- ⬜ Leak-safe preprocessing inside the pipeline (imputation, encoding, scaling, outlier handling).
- ⬜ Feature engineering (features computable at purchase time — see rules below).
- ⬜ Feature selection with an explicit strategy (filter / wrapper / embedded / combined).
- ⬜ ≥ 5 algorithms compared under the same assessment strategy.
- ⬜ Hyperparameter tuning.
- ⬜ Choose and justify the evaluation metric (the positive class is likely imbalanced — think F1 / PR-AUC / ROC-AUC, not just accuracy).

## Phase 3 — Regression pipeline (`spend_next_90d`) — 4 points
- ⬜ Explore the target (only customers who actually returned have spend > 0).
- ⬜ ≥ 4 algorithms.
- ⬜ Own preprocessing + feature engineering + feature selection + tuning for regression.
- ⬜ Coherence with classification (regression only predicts spend for rows the classifier says will return).
- ⬜ Evaluate on the test set with RMSE, MAE and R² (on customers who actually returned).

## Phase 4 — Deployment — 2 points
- ⬜ One pipeline per task that runs entirely from the terminal, without editing code:
  - **Train**: raw data → saved model (predicting never retrains).
  - **Batch predict** `test.csv`: write the Kaggle submission (`ID`, `repeat_purchase_90d`) **and** the spend predictions (`ID`, `repeat_purchase_90d`, `spend_next_90d`) for the rows predicted to return.
- ⬜ Client interface: for a new purchase, return the repeat-purchase probability + decision **and** the expected spend.

## Phase 5 — Explainability + open-ended section — 3 points
- ⬜ SHAP/LIME on both models: global **and** per-customer explanations.
- ⬜ Open-ended section (makes the project stand out): commercial dashboard, full UI, error analysis, ablation, temporal stability, calibration, spend uncertainty, …

## Phase 6 — Package & submit
- ⬜ Zip `Group17_ETAI_2627.zip` with all the code used to decide and produce the final results (exploration only if relevant).
- 🟡 Repo README explaining how to run on Mac and Windows — group + data added, "how to run" still minimal.
- ⬜ Kaggle submission (required for that component).
- ⬜ Verify the repo clones and runs end-to-end without interruption (they will clone and run it — failures are heavily penalized).

## Deliverables
1. `Group17_ETAI_2627.zip` — all project code.
2. GitHub link — final pipelines + `README.md` (run on Mac/Windows) + `config.yaml` + `requirements`.
3. Kaggle submission — identical to the pipeline output.

## Rules that can't be broken
- Features must be computable at purchase time; each test row is predicted using only that row + training data + `clientes.csv` (never other test rows).
- No AutoML (Lazy Predict, FeatureTools, TSFresh, and similar).
- Allowed: scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, LIME, imbalanced-learn, TensorFlow/Keras, PyTorch.
- No citing ChatGPT/LLMs; peer-reviewed sources only (avoid Medium / TowardsDataScience).
- No theoretical explanations of class topics.
- Only what's in the zip or the repo counts.
- The repo must run without interruption.
- Don't include anything you can't explain — you may be asked about any part of the code.

## Dates & grade
- **Delivery: 22 December, 18:00.**
- Late: −1 point/day (max 3 days). After that, not accepted.
- Early: +0.15 point/day (max +1 point).
- Grade: 20 points.

### Grading breakdown (prioritise by this)

| Criterion | Weight | Grade |
|---|---|---|
| Pipeline structure & code quality | 15% | 3 |
| Data exploration & cleaning | 15% | 3 |
| Classification (Kaggle 1 · ≥5 algos 1 · preprocessing/FE 1 · feature selection 0.75 · tuning 0.75 · metric 0.5) | 25% | 5 |
| Regression (≥4 algos · preprocessing/FE/FS/tuning · coherence · RMSE/MAE/R² on test) | 20% | 4 |
| Explainability & open-ended | 15% | 3 |
| Deployment | 10% | 2 |

## Where to start
1. EDA + cleaning on `train.csv` (foundation of everything; well-documented = guaranteed 3 points).
2. Classification baseline end-to-end (preprocessing + 1 model + metric + Kaggle submission) — close the loop early.
3. Define the temporal assessment strategy before comparing models.
