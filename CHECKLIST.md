# Step-by-step plan

> Working checklist for the ETAI group project (Group 17). Tracks what still needs to be done; the grading breakdown (out of 20) is at the bottom.

Legend: ✅ done · 🟡 started / partial · ⬜ not started

## Current status (summary)

- ✅ Repo scaffold in the practical-class structure: a single entry point `main.py` (no command = the whole pipeline; commands `train`, `predict`, `client`, `compare`, `assess`, `explain`, `dashboard`), logic in `src/commands/` and `src/`, dashboard in `app/`, scoreboard `results/runs.csv` and per-run reports.
- ✅ Data loading + cleaning + feature engineering (`src/data.py`, `src/preprocessing.py`, `src/features.py`).
- ✅ `notebooks/miguel_eda.ipynb` — EDA + cleaning + generic noise detection (`src/signal_check.py`).
- ✅ Classification pipeline end-to-end (Phase 2): preprocessing, feature engineering, feature selection, 5 algorithms, tuning, metric, Kaggle submission.
- ✅ Regression (Phase 3); ✅ deployment (Phase 4: train / predict / client work; client still takes a full purchase row) and a commercial dashboard (`app/dashboard.py`, `python main.py dashboard`; run `python main.py` first); ✅ explainability (Phase 5), 🟡 packaging (Phase 6: repository ready, zip still to be made).
- ✅ Final models: logistic regression (CV F1 0.752, hold-out F1 0.783, threshold 0.358) and linear regression for the spend (hold-out RMSE 2,320 EUR); submitted file `ATI_Group_17_Version15.csv`, Kaggle 0.812.

## Phase 0 — Repo setup
- ✅ Confirm the GitHub repo structure (`src/` modules + `data/` + `config.yaml` in place).
- ✅ `config.yaml` with every choice — `data`, `preprocessing`, `feature_engineering`, `feature_selection`, `cv`, `models`, `tuning`, `output`.
- ✅ `requirements.txt` — has `scikit-learn`, `optuna`, `xgboost`, `lightgbm`; also `matplotlib`, `streamlit`, `pytest`, `shap`, `lime`; all pinned to the exact versions the saved models were trained with (Python 3.14).
- ✅ Model-assessment strategy — temporal with a 98-day gap (`src/splits.py`, `cv.gap_days`): rows sorted by `purchase_date`, latest 20% held out, expanding-window CV; folds and holdout never train on the 98 days before their validation period; same folds for tuning and out-of-fold predictions.

## Phase 1 — Exploration & cleaning (3 points)
- ✅ EDA: distributions, missing values, duplicates, invalid values, outliers — `notebooks/miguel_eda.ipynb`.
- ✅ Fix data errors — `clean_data` in `src/preprocessing.py` (train only: drops duplicates and the 65 blank rows; all rows: recomputes the corrupted `prior_mean_purchase_value` from total/count, nulls impossible negatives, recovers missing history values from row identities — `derive_columns`); drops `random_noise`, `document_series` (a time proxy), `Total Liquido`, `Total a Pagar` (`commercial_zone` and `payment_type` are kept, unseen levels → `"other"`); categoricals get a `"missing"` level and levels < 30 rows are grouped into `"other"`.
- ✅ Row-wise validity rules (`row_constraints`): placeholder/inflated `spend_365d` and impossible `prior_max_purchase_value` → NaN (train and test).
- ✅ Customer-weighted evaluation (weighted by 1/rows of customer, without top-10 customers) and optional customer-weighted training (`training.customer_weighting`, on).
- ✅ Document every cleaning decision with its rationale — `notebooks/miguel_eda.ipynb` §2 and `notebooks/data_cleaning.ipynb` (verdict table + ablation).
- ✅ Assess `random_noise` and detect other noisy features generically — `src/signal_check.py` (`detect_noise`), `notebooks/miguel_eda.ipynb` §7, §9.

## Phase 2 — Classification pipeline (`repeat_purchase_90d`) — 5 points
- ✅ Leak-safe preprocessing inside the pipeline (`src/model.py`): median/most-frequent impute, winsorize (1–99%), `RobustScaler`, `TargetEncoder`.
- ✅ Feature engineering — 12 row-wise features in `config.yaml` (`src/features.py`; the absolute-discount copy was removed, it duplicated the discount columns).
- ✅ Feature selection — `VoteSelector` (RF + GradientBoosting + L1-LR vote) inside the pipeline.
- ✅ ≥ 5 algorithms compared under the same CV — LogisticRegression, RandomForest, HistGradientBoosting, XGBoost, LightGBM.
- ✅ Hyperparameter tuning — Optuna (TPE), search spaces per model in `config.yaml`.
- ✅ Metric chosen and justified — ROC-AUC for tuning, F1 (the Kaggle metric) for the model choice and the threshold (README §Evaluation metric); a stricter rolling-threshold CV F1 is reported next to it; scores of every run are in `results/runs.csv` and the README (final model: logistic regression).
- ✅ Kaggle submission — `python main.py predict` writes the versioned `ATI_Group_17_VersionNN.csv`; submitted: Version15, score 0.812.

## Phase 3 — Regression pipeline (`spend_next_90d`) — 4 points
- ✅ Explore the target — only returners have spend; 3,425 training rows; right-skewed (skew 3.04) → `log1p` target.
- ✅ ≥ 4 algorithms — LinearRegression, RandomForest, HistGradientBoosting, XGBoost, LightGBM regressors.
- ✅ Own preprocessing + feature engineering + feature selection + tuning — continuous target-encoding, regression `VoteSelector` (RF + GBM + Lasso), Optuna.
- ✅ Coherence with classification — trains only on returners and is applied only to the purchases the classifier predicts will return (`src/predict.py`); the others get 0.
- ✅ Evaluate on the test set — RMSE/MAE/R² in EUR (custom scorers). Scores: see the README and the run reports in `results/` (final model: linear regression).

## Phase 4 — Deployment — 2 points
- ✅ One pipeline per task that runs entirely from the terminal, without editing code (`python main.py` runs everything; `train`, `predict` as separate commands):
  - **One command**: `python main.py` trains only if the saved models are missing or were trained with a different config (config hash stored in the model), then predicts; `--retrain` forces the training. The two trained models are committed, so a fresh clone only predicts.
  - **Train**: raw data → saved model (predicting never retrains).
  - **Batch predict** `test.csv`: write the Kaggle submission (`ID`, `repeat_purchase_90d`) **and** the spend predictions (`ID`, `repeat_purchase_90d`, `spend_next_90d`) for the rows predicted to return.
- 🟡 Client interface (`python main.py client`): for a new purchase, the repeat-purchase probability + decision **and** the expected spend. Works by test ID, CSV or JSON; still to do: build the history features of a returning customer from their past purchases instead of asking for them.

## Phase 5 — Explainability + open-ended section — 3 points
- ✅ SHAP on both saved models, global **and** per-customer (`python main.py explain`; `src/explain.py`, `src/explain_report.py`): bar, beeswarm, dependence, grouped view (groups in `config.yaml`, correlation evidence), 13 local waterfall cases (7 from test.csv incl. the retention opportunity and the same customer at two purchases, hold-out false positive / negative, 3 regression cases). Native scales: probability / log-odds for the classifier, log1p(spend) with factors for the regressor; additivity tested (`tests/test_explain.py`). Plots and summary in `reports/explain/`.
- ✅ Cross-checks (comparison only): permutation importance on the hold-out vs SHAP (Spearman, side-by-side `reports/explain/rankings_*.png`), linear-regression coefficients vs SHAP, LIME vs SHAP on the same cases.
- ✅ LIME trust checks (week 13): fidelity R² and local prediction per case (5 of 13 reach 0.3), top-3 stability over seeds 0/1/2 (same in 6 of 13); SHAP next to LIME for single customers (`reports/explain/person_*.png`).
- ✅ The two class questions answered in `reports/EXPLAINABILITY.md` (top 3 by permutation and SHAP; a high and a low probability customer with SHAP and LIME).
- ✅ Reasons (`reason_1` to `reason_3`) and the 80% range are in `results/spend_predictions_detailed.csv`; the official `results/spend_predictions.csv` has exactly `ID`, `repeat_purchase_90d`, `spend_next_90d` and the Kaggle file two columns (`tests/test_predict_files.py`).
- ✅ `explain` only reads the saved models (their checksums are the same before and after).
- ✅ Purchase history in the client (`--history N|all`, `--since YEAR`) and the dashboard (summary, purchase list with a date-range choice, first-purchase context for new customers; `src/history.py`, config `history:` keys `high_volume_first_purchase_quantile` and `min_similar_group`; `tests/test_history.py`).
- ✅ Model-score explanations are written up for the final models in `reports/EXPLAINABILITY.md` (non-causal wording; the team can still edit the business interpretation).
- ✅ Review-round fixes (`reports/FIXES_ROUND.md`): A1 `document_series` dropped (a time proxy), A2 one preprocessing block for both tasks tested and reverted (the regressor keeps its own settings), A3 no class weights, A4 ensemble re-tested with 10 folds (not adopted), A5 `regression.smearing` removed, A6 rows without a date (all blank, already dropped; explicit drop + counter), A7 `src/signal.py` -> `signal_check.py` and `src/evaluate.py` -> `metrics.py`, A8 config keys audited.
- ✅ Spend uncertainty (`reports/CONFORMAL.md`): conformal intervals (weighted default, chosen on the CV folds) in client / dashboard / spend_predictions_detailed.csv, and a revenue range by simulation as an analysis in `evaluate` only (matched draws, chosen on the CV folds); drift alarm (PSI on the behaviour features, `reports/DRIFT.md`) in predict and the dashboard; ranked list by value at risk in the dashboard. Tests: `test_conformal`, `test_revenue_range`, `test_drift`, `test_incentive`.
- ✅ Walk-forward retraining (`reports/WALK_FORWARD.md`): labels rebuilt from purchases agree 99.75% (spend: `Total a Pagar`, 97.45% exact); on our hold-out monthly retraining gives ROC-AUC +0.002 and F1 -0.004..0 (not significant) for the tuned model, and narrows the spend underestimate only from 71.8% to 76.5%. Not used: no significant gain for the tuned model (the candidate command was removed; `tests/test_walk_forward.py` proves the evaluation cannot leak).
- ✅ Ensemble check (`reports/ENSEMBLE_CHECK.md`): mean of 4 tuned models vs the random forest deployed at that time, both with thresholds from out-of-fold probabilities only; CV F1 +0.002 (paired p = 0.42), CV ROC-AUC +0.009 (p = 0.03, corrected 0.16), hold-out F1 0.8005 vs 0.7912; averaged probability-scale SHAP is feasible (additivity error 1.4e-4) but slower; 10-fold re-test against the logistic regression: F1 +0.005 (p = 0.25); decision: keep the single model, ensemble "tested, not adopted".
- ✅ Regressor bias (`reports/REGRESSOR_BIAS.md`): the log-target regressor predicts 71% of the real mean spend of returners; four corrections compared on out-of-fold predictions (smearing, ratio, raw target); none brings the combined revenue closer to real (the classifier's false alarms offset the bias), so the default stays `regression.bias_correction: none`; the option, the stored factor and a test are in place.
- ✅ Expected spend evaluated for all hold-out customers (`python main.py evaluate`, `reports/EXPECTED_SPEND.md`): RMSE / MAE with non-returners = 0, four-case error split, total revenue, two baselines, version 2 for comparison, plus two checks (does the regressor underestimate big spenders? how do the returners with no real spend differ?); `tests/test_expected_spend.py`.
- ✅ Calibration (`calibration` config, `python main.py calibration`, `reports/CALIBRATION.md`): reliability plot, logistic regression already close to calibrated, hold-out Brier 0.1858 -> 0.1841 (isotonic); decision and submission stay on the raw probabilities, value-weighted spend uses the calibrated one.
- ✅ Review fixes: redundant engineered discount column removed, cyclical month / weekday (`data.cyclical_dates`), saved bundle records the features of the refit pipeline.
- ✅ Explanations in the client (top 3 reasons for the decision and the spend) and in the dashboard ("What influenced the model score?" panel, value-weighted predicted spend).
- ✅ Open-ended section: commercial dashboard, calibration, spend uncertainty, drift alarm, ranked list for action, walk-forward study, ablations and error analysis (`reports/README.md` lists them).
- ✅ Final round: saved models committed and versions pinned; unused options and commands removed (AdaBoost, oblique forest, "recent" threshold, `discount_impact`, `experiment`, walk-forward candidate); rolling-threshold CV F1; documentation brought up to date (README core pipeline and new-customer sections, report index).

## Phase 6 — Package & submit
- ⬜ Zip `Group17_ETAI_2627.zip` with all the code used to decide and produce the final results (exploration only if relevant).
- ✅ Repo README explaining how to run on Mac and Windows.
- ✅ Kaggle submission (Version15, 0.812).
- ✅ Fresh clone verified on Mac (new venv, pytest, pipeline reuses the saved models, submission identical to Version15). ⬜ Not yet run on a Windows machine.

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

## Still to do
1. Zip `Group17_ETAI_2627.zip` and send it with the GitHub link.
2. Every member reads the README and the reports and can explain the code.
