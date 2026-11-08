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

Install the packages in `requirements.txt`, then run:

```text
python main.py
```

`main.py` runs the full pipeline: load → clean → feature engineering → tune each model → cross-validate → compare → evaluate the best on the held-out test set. Results are written to `results/` and the best model to `models/best_model.joblib`.

To generate the Kaggle submission, run:

```text
python predict.py
```

This predicts `test.csv` with the saved model and writes `results/submission.csv` (`ID`, `repeat_purchase_90d`).

## Assessment strategy

The `test.csv` rows are *later* purchases, so the pipeline respects temporal order: rows are sorted by `purchase_date`, the latest 20% is held out as the test set, and cross-validation uses `TimeSeriesSplit` (no shuffling). This keeps the evaluation honest under any behaviour drift over time.

## Evaluation metric

The classifier is selected and scored with **ROC-AUC**. The positive class (`repeat_purchase_90d = 1`) is only slightly imbalanced (~56%), but ROC-AUC is preferred over accuracy because:

- It measures ranking quality across every decision threshold, so it does not depend on an arbitrary cut-off.
- It is stable under class imbalance and lets us compare models with different operating points.
- It matches the final client interface, which reports a "probability of returning" rather than a hard label.

ROC-AUC is reported alongside average precision (PR-AUC, informative when the positive class is rare), F1, balanced accuracy and accuracy for completeness.

## What to do next

The full step-by-step plan for the project is in [`CHECKLIST.md`](CHECKLIST.md).
