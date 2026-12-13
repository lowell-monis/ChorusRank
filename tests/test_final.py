import numpy as np
import pandas as pd
import pytest

from chorusrank.models.final import BALANCE, SELECTORS, CorrelationFilter, final_pipeline, kept_features


def data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 30)), columns=[f"f{i}" for i in range(30)])
    X["f29"] = X["f0"] * 1.0001
    y = (X["f0"] + X["f1"] + rng.normal(0, 0.5, n) > 2.2).astype(int).to_numpy()
    return X, y


@pytest.mark.parametrize("selector", SELECTORS)
def test_every_selector_keeps_the_informative_features(selector):
    X, y = data()
    pipe = final_pipeline(selector, k=8).fit(X, y)
    kept = kept_features(pipe, list(X.columns))
    assert "f1" in kept
    assert pipe.predict_proba(X).shape == (len(X), 2)


@pytest.mark.parametrize("balance", BALANCE)
def test_resampling_happens_only_in_fit(balance):
    X, y = data()
    pipe = final_pipeline(balance=balance).fit(X, y)
    assert len(pipe.predict_proba(X)) == len(X)


def test_correlation_filter_drops_one_of_a_copied_pair():
    X, _ = data()
    keep = CorrelationFilter(0.95).fit(X.to_numpy()).get_support()
    assert keep[0] and not keep[29]


def test_resampling_never_asks_for_more_than_exists():
    from chorusrank.models.final import fewer_negatives, more_positives

    y = np.array([1] * 30 + [0] * 70)
    assert fewer_negatives(y, 0.1) == {0: 70}
    assert more_positives(y, 0.1) == {1: 30}
    y = np.array([1] * 5 + [0] * 1000)
    assert fewer_negatives(y, 0.1) == {0: 50}
    assert more_positives(y, 0.1) == {1: 100}
