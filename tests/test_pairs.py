"""
Checks the pair model helpers: labels from account labels, pairs inside hand-labelled clusters, edge
evidence for pairs that never linked, and that a held-out cluster never trains its own scores.
"""

import numpy as np
import pandas as pd

from chorusrank.graph import EDGE_COLUMNS, cluster_pairs, leave_one_cluster_out, pair_labels, with_edge_evidence


def test_pair_label_is_same_label_and_missing_when_unknown():
    edges = pd.DataFrame({"a": ["x", "x", "y"], "b": ["y", "z", "w"]})
    y = pd.Series({"x": 1.0, "y": 1.0, "z": 0.0, "w": np.nan})
    got = pair_labels(edges, y)
    assert got.iloc[0] == 1 and got.iloc[1] == 0 and np.isnan(got.iloc[2])


def test_cluster_pairs_cover_every_pair_once():
    got = cluster_pairs({"C1": {"a", "b", "c"}, "C2": {"a", "b"}}, {"C1": True, "C2": False})
    assert len(got) == 3 and set(got["coordinated"]) == {1}


def test_pairs_without_a_link_get_zero_evidence():
    pairs = pd.DataFrame({"a": ["a", "a"], "b": ["b", "c"]})
    edges = pd.DataFrame({"a": ["a"], "b": ["b"], **{c: [2.0] for c in EDGE_COLUMNS}})
    got = with_edge_evidence(pairs, edges).set_index("b")
    assert got.loc["b", "coactions"] == 2 and got.loc["c", "coactions"] == 0


def test_held_out_cluster_is_scored_by_others_only():
    X = pd.DataFrame({"f": [0.0, 0.1, 1.0, 1.1, 0.0, 1.0]})
    y = np.array([0, 0, 1, 1, 0, 1])
    clusters = np.array(["n", "n", "c", "c", "only", "only"])
    got = leave_one_cluster_out(X, y, clusters)
    assert got[2] > got[0] and not np.isnan(got).any()
    one_class = leave_one_cluster_out(X.iloc[:4], y[:4], clusters[:4])
    assert np.isnan(one_class).all()


def test_link_labels_follow_the_gold_rules():
    import numpy as np
    import pandas as pd

    from chorusrank.graph.pairs import link_components, link_labels

    edges = pd.DataFrame({"a": ["u1", "u1", "u3", "u5", "u7"], "b": ["u2", "u3", "u4", "u6", "u8"]})
    accounts = pd.Series({"u1": 1, "u2": 1, "u3": 0})
    clusters = {"C1": ({"u5", "u6"}, True), "C2": ({"u7", "u8"}, False)}
    labels = link_labels(edges, accounts, clusters)
    assert labels.tolist()[:2] == [1.0, 0.0]
    assert np.isnan(labels[2])
    assert labels.tolist()[3:] == [1.0, 0.0]
    components = link_components(edges)
    assert components[0] == components[1] == components[2]
    assert components[3] != components[4]
