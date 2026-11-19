"""VoteSelector must keep at least one feature, for the classification and the regression voters.

Run with:  python -m tests.test_vote_selector   (also collected by pytest if it is installed)
"""
import numpy as np

from src.model import VoteSelector


def _check(regression: bool):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))                       # pure noise, tiny fold
    y = rng.normal(size=40) if regression else rng.integers(0, 2, 40)
    selector = VoteSelector(min_votes=4, regression=regression).fit(X, y)  # 4 > 3 voters: nobody qualifies
    assert selector.get_support().sum() == 1
    assert selector.transform(X).shape == (40, 1)


def test_classification_voters_keep_one_feature():
    _check(regression=False)


def test_regression_voters_keep_one_feature():
    _check(regression=True)


if __name__ == "__main__":
    test_classification_voters_keep_one_feature()
    test_regression_voters_keep_one_feature()
    print("ok")
