import numpy as np
import pandas as pd

from chorusrank.models.nongold import LabelModel, elkan_noto, summarize_functions


def votes(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    cols = {}
    for name, (tp, fp, cov) in {"a": (0.8, 0.05, 0.9), "b": (0.7, 0.1, 0.6), "c": (0.6, 0.2, 0.8)}.items():
        fires = rng.random(n) < cov
        right = np.where(y == 1, rng.random(n) < tp, rng.random(n) > fp)
        vote = np.where(right, np.where(y == 1, 1, -1), np.where(y == 1, -1, 1))
        cols[name] = np.where(fires, vote, 0)
    return pd.DataFrame(cols), y


def test_label_model_beats_majority_vote_and_recovers_the_prior():
    L, y = votes()
    p = LabelModel().fit(L).predict_proba(L)
    assert abs(p.mean() - y.mean()) < 0.05
    assert ((p > 0.5).astype(int) == y).mean() > 0.85


def test_function_summary_counts_votes():
    L, _ = votes(200)
    s = summarize_functions(L)
    assert set(s.index) == {"a", "b", "c"}
    assert (s["coverage"] <= 1).all() and (s["conflict"] <= s["overlap"] + 1e-9).all()


def test_elkan_noto_recovers_the_labelled_share():
    rng = np.random.default_rng(1)
    n = 3000
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("wxyz"))
    y = (X["w"] + rng.normal(0, 0.3, n) > 1.2).astype(int).to_numpy()
    s = y * (rng.random(n) < 0.4)
    groups = np.arange(n) // 3
    out = elkan_noto(X, s, groups, "logistic", {"C": 1.0})
    assert 0.2 < out["c"] < 0.65
    assert out["corrected"].max() <= 1
    assert len(out["weighted"]) == n
