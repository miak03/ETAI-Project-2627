"""Walk-forward retraining: a row is only ever predicted by a model trained on rows at least `gap_days` older than the row's retrain date.

In production a shop retrains as time goes on, using every purchase whose 90-day label is complete. Here a "retrain date" s starts a
window [s, next s): the model for that window is trained on the rows dated before s - gap_days (their 90-day labels end before s - 8 days,
so they are known at s) and predicts the rows of the window; nothing dated on or after s is ever used for those rows. Labels the files do not
carry (the test rows) are rebuilt from the purchases dated before s only (`reconstruct_labels`).
"""
import numpy as np
import pandas as pd


def windows(first, end, step_months: int) -> list:
    """[(s, next_s)] retrain windows: s = first + k * step_months months, up to `end` (exclusive, the last window ends at `end`)."""
    first, end = pd.Timestamp(first), pd.Timestamp(end)
    starts, k = [], 0
    while True:
        s = first + pd.DateOffset(months=step_months * k)
        if s >= end:
            break
        starts.append(s)
        k += 1
    return [(s, starts[i + 1] if i + 1 < len(starts) else end) for i, s in enumerate(starts)]


def training_mask(dates, s, gap_days: int) -> np.ndarray:
    """Rows a model retrained at s may use: at least gap_days older than s (by calendar day: day <= s - gap_days).

    Their 90-day label windows end at least gap_days - 90 days before s, so every label is known at s.
    """
    days = pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize()
    return (days <= pd.Timestamp(s).normalize() - pd.Timedelta(days=gap_days)).to_numpy()


def window_mask(dates, s, next_s) -> np.ndarray:
    """Rows predicted by the model retrained at s: dated in [s, next_s)."""
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return ((d >= pd.Timestamp(s)) & (d < pd.Timestamp(next_s))).to_numpy()


def reconstruct_labels(purchases: pd.DataFrame, as_of, horizon: int = 90, customer: str = "customer_id", date: str = "date",
                       amount: str = "amount") -> pd.DataFrame:
    """Rebuild repeat_purchase_90d and spend_next_90d from purchases dated BEFORE `as_of` only.

    For purchase t of a customer: label 1 if the customer has a later purchase (a later day) within `horizon` days, spend = the sum of `amount` over
    those purchases. Only purchases with a complete window (t + horizon < as_of) get a value (the others are NaN: unknown at `as_of`).
    Purchases dated on or after `as_of` are ignored, even if present in `purchases`. Same index as `purchases`.
    """
    as_of = pd.Timestamp(as_of)
    p = purchases[[customer, date, amount]].copy()
    p[date] = pd.to_datetime(p[date]).dt.normalize()
    out = pd.DataFrame({"label": np.nan, "spend": np.nan}, index=purchases.index)
    known = p[p[date] < as_of]
    for _, g in known.groupby(customer):
        g = g.sort_values(date, kind="stable")
        t = g[date].to_numpy("datetime64[ns]")
        a = g[amount].fillna(0).to_numpy(dtype=float)
        first_later = np.searchsorted(t, t, side="right")
        last_in_window = np.searchsorted(t, t + np.timedelta64(horizon, "D"), side="right")
        cum = np.r_[0.0, np.cumsum(a)]
        complete = (t + np.timedelta64(horizon, "D")) < np.datetime64(as_of)
        label = (last_in_window - first_later > 0).astype(float)
        spend = cum[last_in_window] - cum[first_later]
        out.loc[g.index[complete], "label"] = label[complete]
        out.loc[g.index[complete], "spend"] = np.where(label[complete] == 1, spend[complete], np.nan)
    return out


# --------------------------------------------------------------------------------------------------
# Walk-forward prediction of a later period (the Kaggle test set)
# --------------------------------------------------------------------------------------------------

def predict_walk_forward(X_train, y_train, spend_train, dates_train, X_test, dates_test, purchases: pd.DataFrame, n_train_purchases: int,
                         make_classifier, regressor: dict, threshold: float, gap_days: int = 98, step_months: int = 1,
                         reestimate_threshold=None, log=print) -> pd.DataFrame:
    """Predict `X_test` window by window; each row is predicted by a model retrained at the start s of its window.

    For the window [s, next s): training rows = all `X_train` rows with day <= s - gap_days (real labels) plus the test rows with day <= s - gap_days,
    whose labels and spends are rebuilt from the purchases dated before s only (`reconstruct_labels`); the classifier (`make_classifier()`, a fresh
    estimator with fit / predict_proba) and the regressor (a bundle dict: pipeline, log_target, bias settings) are refit on them and predict the
    window's test rows. `purchases` lists every purchase of train and test (columns customer_id, date, amount), the first `n_train_purchases` rows
    being the training rows in the order of `X_train`, the rest the test rows in the order of `X_test`. `reestimate_threshold(model_factory, X, y, dates)`
    (optional) returns the threshold from out-of-fold probabilities of the rows available at s; otherwise `threshold` is used throughout.
    Returns one row per test row: window_start, probability, decision, threshold, spend (EUR, 0 unless predicted to return), train_rows.
    """
    from sklearn.base import clone
    from src.bias_correction import bundle_eur

    dates_train, dates_test = pd.to_datetime(pd.Series(np.asarray(dates_train))), pd.to_datetime(pd.Series(np.asarray(dates_test)))
    y_train, spend_train = np.asarray(y_train, dtype=float), np.asarray(spend_train, dtype=float)
    n_train, n_test = len(X_train), len(X_test)
    window_start = np.full(n_test, np.datetime64("NaT", "ns"))
    probability, threshold_used, spend_out = np.full(n_test, np.nan), np.full(n_test, np.nan), np.zeros(n_test)
    decision_out, rows_out = np.full(n_test, -1), np.zeros(n_test, dtype=int)
    for s, nxt in windows(dates_test.min(), dates_test.max() + pd.Timedelta(days=1), step_months):
        predict_rows = np.where(window_mask(dates_test, s, nxt))[0]
        if not len(predict_rows):
            continue
        rebuilt = reconstruct_labels(purchases, as_of=s).iloc[n_train_purchases:].reset_index(drop=True)       # purchases dated before s only
        train_rows = np.where(training_mask(dates_train, s, gap_days))[0]
        test_rows = np.where(training_mask(dates_test, s, gap_days) & rebuilt["label"].notna().to_numpy())[0]
        X_fit = pd.concat([X_train.iloc[train_rows], X_test.iloc[test_rows]], ignore_index=True)
        y_fit = np.r_[y_train[train_rows], rebuilt["label"].to_numpy()[test_rows]]
        spend_fit = np.r_[spend_train[train_rows], rebuilt["spend"].to_numpy()[test_rows]]
        model = make_classifier().fit(X_fit, y_fit)
        thr = reestimate_threshold(make_classifier, X_fit, y_fit, pd.concat([dates_train.iloc[train_rows], dates_test.iloc[test_rows]], ignore_index=True)) \
            if reestimate_threshold else threshold
        prob = model.predict_proba(X_test.iloc[predict_rows])[:, 1]
        decision = (prob >= thr).astype(int)
        reg_rows = np.where((y_fit == 1) & ~np.isnan(spend_fit))[0]
        reg_model = clone(regressor["pipeline"]).fit(X_fit.iloc[reg_rows], np.log1p(spend_fit[reg_rows]) if regressor.get("log_target") else spend_fit[reg_rows])
        spend = np.where(decision == 1, bundle_eur(regressor, reg_model.predict(X_test.iloc[predict_rows])), 0.0)
        window_start[predict_rows], probability[predict_rows], decision_out[predict_rows] = np.datetime64(s), prob, decision
        threshold_used[predict_rows], spend_out[predict_rows], rows_out[predict_rows] = thr, spend, len(X_fit)
        log(f"  window {s:%Y-%m-%d}: trained on {len(train_rows)} train.csv rows + {len(test_rows)} test rows with rebuilt labels, predicted {len(predict_rows)} rows (threshold {thr:.4f})")
    return pd.DataFrame({"window_start": window_start, "probability": probability, "decision": decision_out, "threshold": threshold_used,
                         "spend": spend_out, "train_rows": rows_out})


def threshold_from_out_of_fold(config: dict):
    """A `reestimate_threshold` callback: the F1-optimal threshold of the out-of-fold probabilities of the available rows (date-gap folds)."""
    from src.evaluate import build_scorers, cross_validate_pipeline, f1_threshold
    from src.splits import date_gap_splits

    def callback(make_classifier, X, y, dates):
        cv = date_gap_splits(dates.reset_index(drop=True), config["cv"]["n_splits"], config["cv"].get("gap_days", 98))
        _, oof = cross_validate_pipeline(make_classifier(), X, np.asarray(y), cv, build_scorers(["roc_auc"]), "roc_auc")
        ok = ~np.isnan(oof)
        return f1_threshold(np.asarray(y)[ok], oof[ok])
    return callback


def predict_test_walk_forward(config: dict, classifier: dict, regressor: dict, step_months: int = 1, reestimate: bool = False, log=print) -> pd.DataFrame:
    """Walk-forward predictions for test.csv with the deployed settings (the saved bundles' pipelines, never re-tuned)."""
    from sklearn.base import clone

    from src.data import classification_xy, load_data, load_training_data
    from src.predict import model_inputs

    data_config = config["data"]
    train, _ = load_training_data(config)
    X_train, y_train, dates_train = classification_xy(train, config)
    spend_train = train[config["regression"]["target"]].reindex(X_train.index).to_numpy(dtype=float)
    rows, X_test = model_inputs(load_data(data_config["test_path"]), config)
    dates_test = pd.to_datetime(rows[data_config["date_column"]]).reset_index(drop=True)
    columns = {"customer_id": data_config["customer_column"], "date": data_config["date_column"], "amount": "Total a Pagar"}
    purchases = pd.concat([train[list(columns.values())].reset_index(drop=True), rows[list(columns.values())].reset_index(drop=True)], ignore_index=True)
    purchases.columns = list(columns)
    log(f"walk-forward prediction: {len(X_train)} train rows, {len(X_test)} test rows, retrain every {step_months} month(s), gap {config['cv'].get('gap_days', 98)} days")
    result = predict_walk_forward(
        X_train, y_train.to_numpy(), spend_train, dates_train.to_numpy(), X_test.reset_index(drop=True), dates_test.to_numpy(), purchases, len(X_train),
        lambda: clone(classifier["pipeline"]), regressor, classifier["threshold"], config["cv"].get("gap_days", 98), step_months,
        threshold_from_out_of_fold(config) if reestimate else None, log)
    result.insert(0, data_config["id_column"], rows[data_config["id_column"]].to_numpy())
    return result
