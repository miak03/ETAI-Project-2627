"""Loading the raw files and turning them into model-ready tables.

Every script starts here: `load_training_data` gives the cleaned, joined, date-sorted training rows,
and `build_X` turns any table (training or new purchases) into the features the pipeline expects,
so training, batch prediction and the client interface all build their inputs the same way.
"""
from functools import lru_cache

import pandas as pd

from src.features import add_date_features, add_features
from src.preprocessing import clean_data


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV file."""
    return pd.read_csv(path)


def join_table(df: pd.DataFrame, path: str, join_key: str, features: list) -> pd.DataFrame:
    """Left-join a table of extra features (e.g. customer-level) on join_key."""
    if not path:
        return df
    table = load_data(path)
    return df.merge(table[[join_key, *features]], on=join_key, how="left")


def split_numeric_categorical(df: pd.DataFrame, features: list):
    """Split columns by dtype into (numeric, categorical)."""
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    return numeric, categorical


def enrich(df: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """Join the customer table and add the date features (rows already cleaned)."""
    df = join_table(df, data_config.get("join_path"), data_config.get("join_key"),
                    data_config.get("join_features", []))
    return add_date_features(df, data_config.get("date_column"), data_config.get("cyclical_dates", False))


def load_training_data(config: dict):
    """Load train.csv, clean it, join the customer table, add date features and sort by date.

    Returns (data, clean_stats): clean_stats counts what every cleaning rule changed on the raw data.
    """
    data_config = config["data"]
    stats = {}
    data = clean_data(load_data(data_config["path"]), data_config, stats=stats)
    data = enrich(data, data_config)
    date_col = data_config.get("date_column")
    if date_col and date_col in data.columns:
        data = data.sort_values(date_col, key=pd.to_datetime)
    return data, stats


@lru_cache(maxsize=4)
def _training_columns(train_path: str) -> tuple:
    """(every column of the training file, its numeric columns): the schema new purchases must follow."""
    train = pd.read_csv(train_path)
    return tuple(train.columns), tuple(train.select_dtypes("number").columns)


def check_new_data(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Make new purchases safe to predict, or stop with a clear message (Week 10 challenge: a safer predict).

    - A column the training data had (apart from the targets) is missing: stop and name it, instead of a
      KeyError deep inside the pipeline.
    - Text in a column that is numeric in training ("?", "n/a", an empty string read as text...): becomes a
      missing value, which the saved imputer then fills, as for any gap. Nothing is learned from the new rows.
    Rows are never dropped: one prediction comes out for every row that goes in.
    """
    data_config = config["data"]
    columns, numeric = _training_columns(data_config["path"])
    targets = {data_config["target"], config["regression"]["target"]}
    missing = [c for c in columns if c not in raw.columns and c not in targets]
    if missing:
        raise ValueError(f"The new data is missing {len(missing)} column(s) the models were trained with: "
                         f"{', '.join(missing)}. Use the columns of test.csv.")
    raw = raw.copy()
    for column in numeric:
        if column in raw.columns and not pd.api.types.is_numeric_dtype(raw[column]):
            raw[column] = pd.to_numeric(raw[column].replace(r"^\s*$", None, regex=True), errors="coerce")
    return raw


def load_scoring_data(path_or_frame, config: dict) -> pd.DataFrame:
    """New purchases (test.csv or a client's row): checked, then the same row-wise cleaning, never dropping a row."""
    raw = load_data(path_or_frame) if isinstance(path_or_frame, str) else path_or_frame.copy()
    raw = check_new_data(raw, config)
    return enrich(clean_data(raw, config["data"], drop_blank_rows=False), config["data"])


def build_X(df: pd.DataFrame, config: dict, drop: list, keep_customer: bool = False) -> pd.DataFrame:
    """Model inputs: drop `drop` (ids, targets, decoys), add the engineered features, drop the redundant columns.

    keep_customer=True keeps the customer id as the last column (used only for weighting/evaluation;
    the preprocessor never turns it into a feature).
    """
    data_config = config["data"]
    X = df.drop(columns=drop, errors="ignore")
    if keep_customer:
        customer = data_config["customer_column"]
        X[customer] = df[customer].to_numpy()
    X = add_features(X, config.get("feature_engineering", []))
    return X.drop(columns=data_config.get("drop_after_features", []), errors="ignore")


def classification_xy(data: pd.DataFrame, config: dict):
    """(X, y, dates) for repeat_purchase_90d, aligned and in date order."""
    data_config = config["data"]
    y = data[data_config["target"]]
    X = build_X(data, config, [data_config["target"], *data_config.get("drop_columns", [])],
                keep_customer=True)
    return X, y, pd.to_datetime(data[data_config["date_column"]]).reset_index(drop=True)


def regression_xy(data: pd.DataFrame, config: dict):
    """(X, y, dates) for spend_next_90d, on the customers who actually returned (and have a spend)."""
    data_config, target = config["data"], config["regression"]["target"]
    returned = (data[data_config["target"]] == 1) & data[target].notna()
    data = data[returned]
    y = data[target]
    X = build_X(data, config, [target, data_config["target"], *data_config.get("drop_columns", [])])
    return X, y, pd.to_datetime(data[data_config["date_column"]]).reset_index(drop=True)
