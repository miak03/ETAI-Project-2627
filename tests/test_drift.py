"""Population Stability Index: 0 for identical data, above 0.25 for a shifted feature, categorical levels and missing values handled."""
import numpy as np
import pandas as pd

from src.drift import drift_lines, drift_table, feature_reference, make_reference, psi, status


def _frame(seed=0, n=5000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.gamma(2.0, 100.0, n), "cat": rng.choice(["x", "y", "z"], n, p=[0.5, 0.3, 0.2])})


def test_psi_of_identical_data_is_zero():
    X = _frame()
    ref = make_reference(X, ["a", "b", "cat"])
    assert all(abs(psi(ref["features"][f], X[f])) < 1e-12 for f in ref["features"])
    assert (drift_table(ref, X).status == "ok").all()


def test_a_shifted_feature_exceeds_the_large_threshold_and_the_others_stay_stable():
    X = _frame()
    ref = make_reference(X, ["a", "b", "cat"])
    new = _frame(seed=1)
    new["a"] = new["a"] + 1.0                                                  # a one-sd shift
    table = drift_table(ref, new).set_index("feature")
    assert table.loc["a", "psi"] > 0.25 and table.loc["a", "status"] == "large"
    assert table.loc["b", "psi"] < 0.1 and table.loc["cat", "psi"] < 0.1
    assert status(0.05) == "ok" and status(0.1) == "moderate" and status(0.25) == "large"


def test_categorical_shift_unseen_levels_and_missing_values():
    X = _frame()
    ref = feature_reference(X["cat"])
    shifted = pd.Series(np.random.default_rng(2).choice(["x", "y", "z", "new"], 5000, p=[0.2, 0.2, 0.2, 0.4]))
    assert psi(ref, shifted) > 0.25                                            # a new level and a different mix
    ref_num = feature_reference(X["a"])
    gaps = X["a"].copy()
    gaps[:2500] = np.nan
    assert psi(ref_num, gaps) > 0.25                                           # half of the values missing is a large shift


def test_alarm_text_names_the_drifting_feature_and_the_advice():
    X = _frame()
    ref = make_reference(X, ["a", "b"], y=np.r_[np.ones(60), np.zeros(40)], predicted_share=0.7)
    new = X.copy()
    new["a"] = new["a"] + 2.0
    text = "\n".join(drift_lines(ref, new, predicted_share=0.8))
    assert "a " in text and "large" in text and "check the model on recent data" in text and "80.0%" in text and "60.0%" in text


def test_only_behaviour_features_decide_the_verdict():
    X = _frame()
    ref = make_reference(X, ["a", "b"], y=np.r_[np.ones(60), np.zeros(40)], predicted_share=0.7)
    new = X.copy()
    new["a"] = new["a"] + 2.0                                                  # "a" is a cumulative feature: shifts by construction
    table = drift_table(ref, new, alarm_features=["b"])
    assert table.set_index("feature")["alarm"].to_dict() == {"a": False, "b": True}
    text = "\n".join(drift_lines(ref, new, predicted_share=0.7, alarm_features=["b"]))
    assert "check the model" not in text and "no behaviour drift" in text and "not used for the alarm: 1 large" in text
    new["b"] = new["b"] * 3.0                                                  # a behaviour feature shifts too
    text = "\n".join(drift_lines(ref, new, predicted_share=0.7, alarm_features=["b"]))
    assert "large behaviour drift" in text and "retraining did not improve" in text
    assert drift_table(ref, new)["alarm"].all()                                # no list: every feature counts (old behaviour)


def test_config_alarm_list_names_real_features():
    from src.config import load_config
    from src.drift import alarm_list
    cfg = load_config("config.yaml")
    alarm = alarm_list(cfg)
    assert alarm and "recency_ratio" in alarm and "prior_total_spend" not in alarm and "customer_since_year" not in alarm
