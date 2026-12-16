# Reports: index, in reading order

The project README (`../README.md`) has the summary. Reports marked *earlier round* were measured while the random forest was the deployed classifier; they are kept as the record of how decisions were made.

## Data

| Report | Question it answers |
|---|---|
| [DERIVE_COLUMNS_CHECK.md](DERIVE_COLUMNS_CHECK.md) | Does recovering missing history values from other columns of the same row help? (*earlier round*) |
| [UNSEEN_ZONES.md](UNSEEN_ZONES.md) | How much do zones that the training data never saw matter? (*earlier round*) |

## Models

| Report | Question it answers |
|---|---|
| [FIXES_ROUND.md](FIXES_ROUND.md) | What did the last review round change, and why are logistic and linear regression the final models? |
| [LR_VS_RF.md](LR_VS_RF.md) | Should the classifier be the random forest instead of logistic regression? (no: no significant gain) |
| [ENSEMBLE_CHECK.md](ENSEMBLE_CHECK.md) | Is an average of four classifiers better than one? (no significant gain; removed from the pipeline, historical) |
| [CLASSIFICATION_CHOICE.md](CLASSIFICATION_CHOICE.md) | How was the classifier chosen before the review round? (historical) |
| [REGRESSOR_BIAS.md](REGRESSOR_BIAS.md) | Why does the spend model predict low, and should it be corrected? |
| [WALK_FORWARD.md](WALK_FORWARD.md) | Would retraining every month help? (no significant gain; removed from the pipeline, historical) |

## Evaluation

| Report | Question it answers |
|---|---|
| [EXPECTED_SPEND.md](EXPECTED_SPEND.md) | How good is the combined prediction (will return, then how much) over all hold-out customers? |

## Uncertainty

| Report | Question it answers |
|---|---|
| [CALIBRATION.md](CALIBRATION.md) | Do the predicted probabilities mean what they say? |
| [CONFORMAL.md](CONFORMAL.md) | How wide is the range around a predicted spend, and does it hold? |

## Explanations

| Report | Question it answers |
|---|---|
| [EXPLAINABILITY.md](EXPLAINABILITY.md) | What do the models associate with returning and with spending more? (tables and plots in [explain/](explain/summary.md)) |

## Drift

| Report | Question it answers |
|---|---|
| [DRIFT.md](DRIFT.md) | How different is test.csv from the training data? |

The scripts behind the measurements, with their raw output, are in [experiments/](experiments/).
