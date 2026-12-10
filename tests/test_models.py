"""
Checks the feature helpers, grouped splits, evaluation measures, and anomaly detectors.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from chorusrank.features.account import before_label, interval_stats, word_variety
from chorusrank.features.network import campaign_groups
from chorusrank.models import Detector, at_threshold, grouped_folds, holdout, leave_one_out, precision_at_k, summary


def test_before_label_drops_later_posts():
    posts = pd.DataFrame({"did": ["a", "a", "b"], "ts": pd.to_datetime([1, 5, 9], unit="D", utc=True)})
    first = pd.Series({"a": pd.Timestamp(3, unit="D", tz="UTC")})
    assert before_label(posts, first)["ts"].dt.day.tolist() == [2, 10]


def test_interval_stats_regular_and_bursty():
    regular = interval_stats(pd.Series(pd.to_datetime(np.arange(0, 1000, 100), unit="s", utc=True)))
    assert regular["t_burstiness"] == -1 and regular["t_gap_under_60s"] == 0
    bursty = interval_stats(pd.Series(pd.to_datetime(list(range(20)) + [10**6], unit="s", utc=True)))
    assert bursty["t_burstiness"] > 0.5
    assert interval_stats(pd.Series(pd.to_datetime([0], unit="s", utc=True))) == {}


def test_word_variety():
    assert word_variety(pd.Series(["a b", "a b"])) == 0.5


def test_campaign_groups_join_edges_and_clusters():
    dids = pd.Index(["a", "b", "c", "d", "e"])
    edges = pd.DataFrame({"a": ["a"], "b": ["b"]})
    sim = pd.DataFrame({"did": ["c", "d", "c"], "nd_cluster": [7, 7, 8]})
    g = campaign_groups(dids, edges, sim)
    assert g["a"] == g["b"] and g["c"] == g["d"] and len({g["a"], g["c"], g["e"]}) == 3


def test_grouped_folds_keep_groups_whole():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 60, 600)
    y = (rng.random(600) < 0.1).astype(int)
    for train, val in grouped_folds(y, groups, 5):
        assert not set(groups[train]) & set(groups[val])
    train, test = holdout(y, groups)
    assert not set(groups[train]) & set(groups[test]) and 0.1 < len(test) / 600 < 0.3


def test_leave_one_out_skips_missing():
    v = np.array(["T1", "T2", None, "T1"], dtype=object)
    out = leave_one_out(v)
    assert [n for n, _, _ in out] == ["T1", "T2"] and out[0][2].tolist() == [0, 3]


def test_leave_one_out_keeps_groups_out_of_training():
    v = np.array(["T1", "T2", "T2", "T1", "T2"], dtype=object)
    groups = np.array([7, 7, 8, 9, 9])
    for name, train, test in leave_one_out(v, groups):
        assert not set(groups[train]) & set(groups[test])
    assert leave_one_out(v, groups)[0][1].tolist() == [2]


def test_measures():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    assert precision_at_k(y, s, 2) == 0.5
    m = summary(y, s, ks=(2,))
    assert np.isclose(m["average_precision"], average_precision_score(y, s)) and np.isclose(m["lift_at_2"], 0.5 / 0.4)
    assert at_threshold(y, s, 0.75) == {"flagged": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_detectors_rank_outlier_first():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    new = pd.concat([X.iloc[:20], pd.DataFrame([[8.0, -8.0, 8.0, -8.0]], columns=list("abcd"))])
    for kind in Detector.KINDS:
        score = Detector(kind, components=2).fit(X).score(new)
        assert np.argmax(score) == 20, kind
