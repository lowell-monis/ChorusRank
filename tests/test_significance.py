"""
Checks the cluster significance test, Benjamini-Hochberg, and the synchrony baseline.
"""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from chorusrank.graph.significance import (
    StratumShuffler, bh_adjust, permutation_test, segment_median, synchrony_baseline, select_testable,
)
from chorusrank.topics import family


def test_bh_matches_scipy():
    p = np.random.default_rng(0).random(200) ** 3
    assert np.allclose(bh_adjust(p), false_discovery_control(p))


def test_segment_median():
    v = np.array([5.0, 1.0, 3.0, 10.0, 2.0])
    seg = np.array([0, 0, 0, 1, 1])
    assert segment_median(v, seg, 2).tolist() == [3.0, 6.0]


def test_shuffle_stays_in_stratum():
    ts = np.arange(10.0)
    strata = np.array([0] * 5 + [1] * 5)
    t = StratumShuffler(ts, strata, seed=1).shuffle()
    assert sorted(t[:5]) == list(range(5)) and sorted(t[5:]) == list(range(5, 10))


def test_tight_cluster_significant_and_loose_not():
    rng = np.random.default_rng(0)
    n = 2000
    ts = rng.uniform(0, 86400, n)
    ts[:6] = 40000 + np.arange(6) * 10
    rows = pd.DataFrame({"cluster": [0] * 6 + [1] * 6, "did": list("abcdef") * 2, "item": [0] * 6 + [1] * 6,
                         "pos": list(range(6)) + list(range(100, 106))})
    res = permutation_test(rows, StratumShuffler(ts, np.zeros(n, int)), n_perm=200)
    assert res.loc[0, "p"] < 0.01 and res.loc[1, "p"] > 0.05


def test_testable_drops_single_account_items():
    rows = pd.DataFrame({"cluster": [7, 7, 7, 9, 9], "did": ["a", "b", "a", "c", "c"],
                         "item": ["x", "x", "y", "z", "z"], "pos": range(5)})
    out = select_testable(rows)
    assert out["cluster_key"].unique().tolist() == [7] and out["item"].tolist() == ["x", "x"]


def test_baseline_flags_triangle_only():
    rows = []
    for item in range(4):
        rows += [(item, d, item * 10000) for d in "abc"]
        rows += [(item, "d", item * 10000)] if item < 2 else []
    nd = pd.DataFrame(rows, columns=["item", "did", "ts"])
    flagged = synchrony_baseline({"nd": nd}, window=1200, min_items=4, n_accounts=100)
    assert flagged["did"].tolist() == ["a", "b", "c"] and flagged["triangles"].tolist() == [1, 1, 1]


def test_family_mapping():
    assert family(pd.Series(["$ETH", "Wallet Recovery", "mr. beast", "repost_graph"])).tolist() == ["F1", "F2", "F3", "other"]
