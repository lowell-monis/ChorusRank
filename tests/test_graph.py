"""
Checks the co-activity graph construction and the from-scratch Louvain against networkx and python-louvain.
"""

import random

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import normalized_mutual_info_score

from chorusrank.graph import (
    WeightedGraph, aggregate, averaging_matrix, best_louvain, build_edges, disparity_filter, item_tables, modularity,
    propagate, sync_pairs, walk,
)


def to_weighted(G):
    """
    Convert a networkx graph with integer nodes 0 to n-1.

    :param G: networkx.Graph, input graph
    :returns: WeightedGraph, same graph
    """
    u, v, w = zip(*[(a, b, d.get("weight", 1.0)) for a, b, d in G.edges(data=True)])
    return WeightedGraph.from_edges(G.number_of_nodes(), u, v, w)


def planted(n_groups=6, size=20, p_in=0.4, p_out=0.01, seed=0):
    G = nx.planted_partition_graph(n_groups, size, p_in, p_out, seed=seed)
    truth = [i // size for i in range(n_groups * size)]
    return G, truth


def test_modularity_matches_networkx():
    G = nx.karate_club_graph()
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, G.number_of_nodes())
    parts = [set(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    assert modularity(to_weighted(G), labels) == pytest.approx(nx.community.modularity(G, parts, weight="weight"))


def test_aggregation_preserves_modularity():
    G = nx.karate_club_graph()
    g = to_weighted(G)
    labels = np.array([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in G])
    h = aggregate(g, labels)
    assert modularity(h, np.arange(h.n)) == pytest.approx(modularity(g, labels))
    assert h.total_weight() == pytest.approx(g.total_weight())


def test_karate_close_to_libraries():
    G = nx.karate_club_graph()
    labels, q = best_louvain(to_weighted(G))
    ref = max(community_louvain.modularity(community_louvain.best_partition(G, random_state=s), G) for s in range(10))
    assert q >= ref * 0.99


def test_planted_partition_recovered():
    G, truth = planted()
    labels, q = best_louvain(to_weighted(G))
    nx_parts = nx.community.louvain_communities(G, seed=0)
    nx_labels = np.empty(G.number_of_nodes(), int)
    for c, part in enumerate(nx_parts):
        nx_labels[list(part)] = c
    assert normalized_mutual_info_score(truth, labels) > 0.95
    assert normalized_mutual_info_score(nx_labels, labels) > 0.9


def test_sync_pairs_window():
    items = pd.DataFrame({"item": [1, 1, 1, 2, 2], "did": ["a", "b", "c", "a", "a"], "ts": [0, 100, 1000, 0, 5]})
    pairs, skipped = sync_pairs(items, window=300)
    assert set(map(tuple, pairs[["a", "b"]].values)) == {("a", "b")}
    assert skipped == []


def test_build_edges_counts_and_idf():
    nd = pd.DataFrame({"item": [1, 1, 2, 2], "did": ["a", "b", "a", "b"], "ts": [0, 10, 500, 520]})
    links = pd.DataFrame({"item": ["u", "u", "v", "v", "v", "v"], "did": ["a", "b", "a", "b", "c", "d"],
                          "ts": [0, 5, 0, 1, 2, 3]})
    targets = pd.DataFrame({"item": ["t", "t"], "did": ["c", "d"], "ts": [0, 900]})
    edges, _ = build_edges({"nd": nd, "link": links, "target": targets}, window=300, n_accounts=100)
    e = edges.set_index(["a", "b"])
    assert e.loc[("a", "b"), "n_nd"] == 2 and e.loc[("a", "b"), "n_link"] == 2 and e.loc[("a", "b"), "coactions"] == 4
    assert e.loc[("c", "d"), "w_link"] < e.loc[("a", "b"), "w_link"]
    assert e["n_target"].sum() == 0


def test_item_tables_drop_self_and_untimed():
    posts = pd.DataFrame({"event_id": [1, 2, 3], "ts": pd.to_datetime([0, 10, None], unit="s", utc=True)})
    sim = pd.DataFrame({"event_id": [1, 2], "did": ["a", "b"], "nd_cluster": [7, 7]})
    ent = pd.DataFrame({"event_id": [1, 1, 3], "did": ["a", "a", "c"], "entity_type": ["url", "hashtag", "url"],
                        "value": ["https://x.io/p", "tag", "https://x.io/p"]})
    inter = pd.DataFrame({"event_id": [1, 2], "src_did": ["a", "b"], "dst_did": ["a", "z"], "is_self": [True, False]})
    t = item_tables(sim, posts, ent, inter)
    assert t["link"]["item"].tolist() == ["https://x.io/p"]
    assert set(map(tuple, t["target"][["did", "item"]].values)) == {("b", "z")}
    assert t["nd"]["ts"].tolist() == [0.0, 10.0]


def test_disparity_keeps_dominant_edge():
    edges = pd.DataFrame({"a": ["h"] * 10 + ["x"], "b": [f"n{i}" for i in range(10)] + ["y"],
                          "weight": [50.0] + [1.0] * 9 + [1.0]})
    kept = disparity_filter(edges, alpha=0.05)
    assert ("h", "n0") in set(map(tuple, kept[["a", "b"]].values))
    assert ("h", "n5") not in set(map(tuple, kept[["a", "b"]].values))


def test_propagation_matches_closed_form():
    from chorusrank.graph.propagation import averaging_matrix, closed_form, propagate

    G = nx.connected_watts_strogatz_graph(40, 4, 0.2, seed=1)
    a, b = np.array(G.edges()).T
    P = averaging_matrix(40, a, b, np.random.default_rng(0).random(len(a)) + 0.1)
    s = np.random.default_rng(1).random(40)
    assert np.allclose(propagate(P, s, 0.7, tol=1e-12), closed_form(P, s, 0.7), atol=1e-8)
    assert np.allclose(propagate(P, s, 0.0), s)


def test_propagation_keeps_isolated_and_separates_cliques():
    from chorusrank.graph.propagation import averaging_matrix, propagate

    G = nx.disjoint_union(nx.complete_graph(10), nx.complete_graph(10))
    G.add_edge(0, 10)
    a, b = np.array(G.edges()).T
    P = averaging_matrix(21, a, b, np.ones(len(a)))
    s = np.zeros(21)
    s[[1, 2]] = 1.0
    s[20] = 0.5
    r = propagate(P, s, 0.85)
    assert r[20] == 0.5
    assert r[3:10].min() > r[11:20].max()


def test_confirmed_links():
    from chorusrank.graph.propagation import confirmed_links

    edges = pd.DataFrame({"a": ["x", "x", "y", "p"], "b": ["y", "z", "z", "q"], "coactions": [1, 1, 1, 1]})
    kept = confirmed_links(edges)
    assert set(map(tuple, kept[["a", "b"]].values)) == {("x", "y"), ("x", "z"), ("y", "z")}


def test_walk_without_restart_averages_neighbours_and_keeps_isolated():
    P = averaging_matrix(3, np.array([0]), np.array([1]), np.array([1.0]))
    start = np.array([1.0, 0.0, 0.7])
    one = walk(P, start, 1)
    assert one[0] == 0.0 and one[1] == 1.0 and one[2] == 0.7
    assert np.allclose(walk(P, start, 0), start)


def test_planted_partition_seeded_clique_scores_higher():
    from sklearn.metrics import roc_auc_score
    a, b = [], []
    for base in (0, 10):
        for i in range(base, base + 10):
            for j in range(i + 1, base + 10):
                a.append(i)
                b.append(j)
    a.append(0)
    b.append(10)
    P = averaging_matrix(20, np.array(a), np.array(b), np.ones(len(a)))
    prior = np.zeros(20)
    prior[:3] = 1.0
    r = propagate(P, prior, 0.85)
    bad = np.r_[np.ones(10), np.zeros(10)]
    assert roc_auc_score(bad[3:], r[3:]) == 1.0
