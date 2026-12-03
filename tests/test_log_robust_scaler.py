import numpy as np
from sklearn.base import clone

from src.preprocessing import LogRobustScaler


def test_logs_only_skewed_columns_and_uses_training_stats():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.lognormal(3, 1.5, 500), rng.normal(0, 1, 500), np.zeros(500)])
    scaler = LogRobustScaler().fit(X)
    assert scaler.log_columns_.tolist() == [True, False, False]   # skewed / symmetric / constant
    Xt = scaler.transform(X)
    assert np.allclose(np.median(Xt, axis=0), 0, atol=1e-9)          # centred on the training median
    assert np.isfinite(Xt).all()                                      # constant column: no division by 0
    new = scaler.transform(np.array([[-5.0, 0.0, 1.0]]))              # negatives work (signed log)
    assert np.isfinite(new).all()
    assert clone(scaler).get_params() == {"skew_threshold": 1.0}
