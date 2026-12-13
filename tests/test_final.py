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


def test_accounts_labelled_before_any_post_are_never_modelled():
    import pandas as pd
    from chorusrank.models.evaluate import target
    table = pd.DataFrame({"y_strict": [1, 0, 1, None], "no_activity_before_label": [False, False, True, False]})
    assert list(target(table, "y_strict").index) == [0, 1, 3]
    assert list(target(table, "y_strict", "drop").index) == [0, 1]


def test_accounts_left_out_are_scored_by_a_model_that_never_saw_them():
    import numpy as np
    import pandas as pd
    from chorusrank.models.evaluate import scores_for_all
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = (X["a"] > 0.8).astype(int).to_numpy()
    keep = np.ones(300, bool)
    keep[:10] = False
    s = scores_for_all("logistic", {"C": 1.0}, X, y, np.arange(300) // 3, keep)
    assert len(s) == 300 and np.isfinite(s).all()


def test_gold_accounts_labelled_before_any_post_are_dropped_with_their_weights_kept(monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_gold

    monkeypatch.setattr(run_gold, "excluded_accounts", lambda snap: pd.Index(["b"]))
    acc = pd.DataFrame({"id": ["a", "b", "c"], "inclusion_probability": [0.5, 0.2, 0.1]},
                       index=pd.Index(["A1", "A2", "A3"], name="item"))
    kept = run_gold.drop_excluded(acc, "2026-12-06")
    assert list(kept["id"]) == ["a", "c"] and list(kept["inclusion_probability"]) == [0.5, 0.1]
    by_id = run_gold.drop_excluded(acc.set_index("id"), "2026-12-06")
    assert list(by_id.index) == ["a", "c"]
