"""Expected spend evaluated the way the shop sees it: one number per customer (purchase), non-returners count as 0 EUR.

The official output (version 1) is the regressor's spend if the classifier says "returns", otherwise 0. The regressor itself
is trained and scored only on customers who returned; here the final number is compared with what was really spent, over
ALL customers of the hold-out, so the classifier's mistakes count too.
"""
import numpy as np
import pandas as pd

CASES = ["correct 'returns'", "false alarm", "missed customer", "correct 'no'"]


def error_metrics(real, pred) -> dict:
    """RMSE and MAE in EUR, and the total revenue (sum) of the predictions and of the real spend."""
    real, pred = np.asarray(real, dtype=float), np.asarray(pred, dtype=float)
    err = pred - real
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "total_predicted": float(pred.sum()), "total_real": float(real.sum())}


def case_of(returned, decided) -> np.ndarray:
    """The four cases of a customer: (returned, decided to return) -> index into CASES."""
    returned, decided = np.asarray(returned, dtype=bool), np.asarray(decided, dtype=bool)
    case = np.empty(len(returned), dtype=int)
    case[returned & decided] = 0        # correct "returns": only the spend estimate can be off
    case[~returned & decided] = 1       # false alarm: spend predicted, real spend 0
    case[returned & ~decided] = 2       # missed customer: predicted 0, real spend > 0
    case[~returned & ~decided] = 3      # correct "no": predicted 0 and real 0, no error
    return case


def four_case_split(returned, decided, real, pred) -> pd.DataFrame:
    """Count, total absolute error and share of the total squared error of each of the four cases.

    The counts add up to the number of customers, the absolute errors to n x MAE, the squared-error shares to 1.
    """
    real, pred = np.asarray(real, dtype=float), np.asarray(pred, dtype=float)
    case = case_of(returned, decided)
    err = pred - real
    total_sq = float((err ** 2).sum())
    rows = []
    for k, name in enumerate(CASES):
        mine = case == k
        rows.append({"case": name, "customers": int(mine.sum()), "total_abs_error": float(np.abs(err[mine]).sum()),
                     "share_of_squared_error": float((err[mine] ** 2).sum() / total_sq) if total_sq > 0 else 0.0})
    return pd.DataFrame(rows)
