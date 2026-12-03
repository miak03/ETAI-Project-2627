import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.model import MeanEnsemble


def test_mean_of_member_probabilities_and_clone():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (X.a + rng.normal(scale=0.5, size=200) > 0).astype(int)
    members = [("lr", Pipeline([("model", LogisticRegression())])),
               ("tree", Pipeline([("model", DecisionTreeClassifier(max_depth=3, random_state=0))]))]
    ensemble = MeanEnsemble(members).fit(X, y)
    expected = (members[0][1].predict_proba(X) + members[1][1].predict_proba(X)) / 2
    assert np.allclose(ensemble.predict_proba(X), expected)
    one_row = ensemble.predict_proba(X.iloc[[5]])                  # a row is scored on its own
    assert np.allclose(one_row, expected[[5]])
    copy = clone(ensemble)                                         # unfitted copy (used by CV and calibration)
    assert not hasattr(copy.members[0][1].named_steps["model"], "coef_")
    assert np.allclose(copy.fit(X, y).predict_proba(X), expected)
