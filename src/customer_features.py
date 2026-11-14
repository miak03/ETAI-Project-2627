"""Customer-level history features that need the label (fitted per fold, leak-safe)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CustomerRepeatRate(BaseEstimator, TransformerMixin):
    """How often a customer came back within `horizon_days` after earlier purchases, shrunk to the mean.

        customer_repeat_rate = (returns + m * g) / (known_purchases + m)

    g is the mean training label; `known_purchases` is how many earlier purchases the rate is based on.
    The customer id and the purchase date must be columns of X; they are only read here, never features.

    * fit_transform (training rows): a row at date t uses only the SAME customer's training rows dated at
      or before t - horizon_days, whose 90-day outcome was already known at t. Never its own label and
      never an unresolved label.
    * fit stores a frozen per-customer table from ALL training rows (every training label is known at the
      cut, thanks to the gap between train and validation) plus g.
    * transform (validation folds, hold-out, Kaggle test) only looks up that frozen table; unknown
      customers get g and known_purchases = 0. It never looks at the other rows being transformed.

    Pipeline.fit calls fit_transform, so the training rows never see the frozen table.
    """

    OUTPUT = ["customer_repeat_rate", "known_purchases"]

    def __init__(self, m: float = 5.0, customer_column: str = "customer_id",
                 date_column: str = "purchase_date", horizon_days: int = 90):
        self.m = m
        self.customer_column = customer_column
        self.date_column = date_column
        self.horizon_days = horizon_days

    def _parts(self, X):
        return (X[self.customer_column].to_numpy(),
                pd.to_datetime(X[self.date_column]).to_numpy("datetime64[ns]"))

    def _shrink(self, returns, known):
        return (returns + self.m * self.g_) / (known + self.m)

    def fit(self, X, y):
        customers, _ = self._parts(X)
        y = np.asarray(y, dtype=float)
        self.g_ = float(y.mean())
        table = pd.DataFrame({"c": customers, "y": y}).groupby("c")["y"].agg(["sum", "count"])
        self.table_ = table
        return self

    def transform(self, X):
        customers, _ = self._parts(X)
        looked_up = self.table_.reindex(customers)
        returns = looked_up["sum"].fillna(0.0).to_numpy()
        known = looked_up["count"].fillna(0.0).to_numpy()
        return self._output(X, returns, known)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        customers, dates = self._parts(X)
        y = np.asarray(y, dtype=float)
        delay = np.timedelta64(self.horizon_days, "D")
        returns = np.zeros(len(X))
        known = np.zeros(len(X))
        order = np.lexsort((dates, customers))
        sorted_customers = customers[order]
        bounds = np.flatnonzero(np.r_[True, sorted_customers[1:] != sorted_customers[:-1], True])
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rows = order[start:stop]                       # this customer's rows, by date
            d, cum = dates[rows], np.r_[0.0, np.cumsum(y[rows])]
            n_resolved = np.searchsorted(d, d - delay, side="right")   # rows dated <= t - horizon
            returns[rows], known[rows] = cum[n_resolved], n_resolved
        return self._output(X, returns, known)

    def _output(self, X, returns, known):
        out = X.copy()
        out["customer_repeat_rate"] = self._shrink(returns, known)
        out["known_purchases"] = known
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.OUTPUT)


class RareLevelsByCustomers(BaseEstimator, TransformerMixin):
    """Group levels held by fewer than `min_customers` distinct customers into "other" (fitted per fold).

    Rows are not the right unit for customer-level columns (a level seen on 40 rows may be one customer
    buying 40 times). Levels never seen in training also become "other"; missing values stay missing (the
    imputer after this step handles them). Columns that are not in X are ignored. The customer id is only
    read here, it is never a feature.
    """

    def __init__(self, min_customers: int = 5, columns=None, customer_column: str = "customer_id"):
        self.min_customers = min_customers
        self.columns = columns
        self.customer_column = customer_column

    def fit(self, X, y=None):
        self.columns_ = [c for c in (self.columns or []) if c in X.columns]
        self.keep_ = {
            c: set(X.groupby(c)[self.customer_column].nunique().loc[lambda n: n >= self.min_customers].index)
            for c in self.columns_
        }
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns_:
            X[c] = X[c].where(X[c].isna() | X[c].isin(self.keep_[c]), "other")
        return X
