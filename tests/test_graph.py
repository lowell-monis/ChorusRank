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
    WeightedGraph, aggregate, best_louvain, build_edges, canonical_url, corrected_times,
    disparity_filter, modularity, sync_pairs, target_items,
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


def test_canonical_url():
    assert canonical_url("https://WWW.Example.com/a/?utm_source=x&id=3#top") == "https://example.com/a?id=3"
    assert canonical_url("https://youtu.be/abc") == "https://youtube.com/abc"
    assert canonical_url("https://example.com/") is None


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


def test_target_items_drop_self():
    ev = pd.DataFrame({"event_id": [1, 2], "did": ["a", "b"], "mentions": [["x", "a"], []],
                       "reply_parent_did": ["a", "y"], "quote_did": [None, "z"]})
    got = set(map(tuple, target_items(ev)[["did", "item"]].values))
    assert got == {("a", "x"), ("b", "y"), ("b", "z")}


def test_corrected_times_replaces_backdated():
    ev = pd.DataFrame({"event_id": [1, 2], "created_at": ["2020-01-01T00:00:00Z", "2026-10-30T00:00:00Z"],
                       "raw_payload": ['{"indexedAt": "2026-10-30T00:00:01Z"}', '{"indexedAt": "2026-10-30T00:00:01Z"}']})
    out = corrected_times(ev)
    assert out.ts_corrected.tolist() == [True, False]
    assert out.t.iloc[0] == pd.Timestamp("2026-10-30T00:00:01Z")


def test_disparity_keeps_dominant_edge():
    edges = pd.DataFrame({"a": ["h"] * 10 + ["x"], "b": [f"n{i}" for i in range(10)] + ["y"],
                          "weight": [50.0] + [1.0] * 9 + [1.0]})
    kept = disparity_filter(edges, alpha=0.05)
    assert ("h", "n0") in set(map(tuple, kept[["a", "b"]].values))
    assert ("h", "n5") not in set(map(tuple, kept[["a", "b"]].values))
