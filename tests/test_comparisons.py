import numpy as np
import pandas as pd

from chorusrank.graph.comparisons import (
    coord_interval, coord_network, coord_shares, coordination_posterior, strong_edges, sybilhunter,
    synchronized_triads, trust_walk,
)


def shares(rows):
    return pd.DataFrame(rows, columns=["did", "item", "ts"])


def test_coord_interval_follows_coornet():
    rows = []
    for i, gap in enumerate([10, 20, 30, 40, 1000, 2000, 3000, 4000, 5000, 6000]):
        rows += [(f"a{i}", f"u{i}", 0.0), (f"b{i}", f"u{i}", float(gap)), (f"c{i}", f"u{i}", float(gap) * 3)]
    s = shares(rows)
    second = np.array([10, 20, 30, 40, 1000, 2000, 3000, 4000, 5000, 6000], dtype=float)
    quick = second[second <= np.quantile(second, 0.1)]
    assert coord_interval(s) == float(np.median(quick))


def test_coord_shares_and_network():
    s = shares([("a", "u1", 0), ("b", "u1", 5), ("c", "u1", 500), ("a", "u2", 100), ("b", "u2", 104),
                ("a", "u3", 0), ("c", "u3", 1000)])
    co = coord_shares(s, interval=10)
    assert set(map(tuple, co[["did", "item"]].to_numpy())) == {("a", "u1"), ("b", "u1"), ("a", "u2"), ("b", "u2")}
    net = coord_network(co, percentile=0.9)
    assert list(map(tuple, net[["a", "b", "weight"]].to_numpy())) == [("a", "b", 2)]


def test_triads_need_four_common_items_in_one_window():
    tight = [(d, f"i{k}", 100.0 * k + j) for k in range(4) for j, d in enumerate("abc")]
    assert synchronized_triads(shares(tight))[["a", "b", "c"]].values.tolist() == [["a", "b", "c"]]
    spread = [(d, f"i{k}", 1000.0 * k + j) for k in range(4) for j, d in enumerate("abc")]
    assert synchronized_triads(shares(spread)).empty
    three = [(d, f"i{k}", 100.0 * k + j) for k in range(3) for j, d in enumerate("abc")]
    assert synchronized_triads(shares(three)).empty


def test_posterior_favours_coordination_for_tight_delays():
    grid = np.linspace(0, 1, 101)
    tight = np.array([[3600, 3650, 3700]] * 6, dtype=float)
    loose = np.array([[3600, 90000, 400000]] * 6, dtype=float)
    assert (grid * coordination_posterior(tight)).sum() > (grid * coordination_posterior(loose)).sum()


def test_strong_edges_keep_triangles_only():
    e = pd.DataFrame({"a": ["x", "x", "y", "z"], "b": ["y", "z", "z", "w"]})
    kept = strong_edges(e)
    assert set(zip(kept["a"], kept["b"])) == {("x", "y"), ("x", "z"), ("y", "z")}


def test_trust_walk_averages_neighbours_and_keeps_isolated():
    accounts = pd.Index(["x", "y", "z", "lonely"])
    e = pd.DataFrame({"a": ["x", "y"], "b": ["y", "z"], "weight": [1.0, 3.0]})
    start = pd.Series({"x": 1.0, "y": 0.0, "z": 0.5, "lonely": 0.2})
    one = trust_walk(accounts, e, start, steps=1)
    assert np.isclose(one["y"], (1.0 * 1 + 0.5 * 3) / 4)
    assert np.isclose(one["x"], 0.0) and np.isclose(one["lonely"], 0.2)


def test_sybilhunter_ignores_test_labels():
    rng = np.random.default_rng(0)
    dids = pd.Index([f"u{i}" for i in range(80)])
    users = pd.DataFrame(rng.normal(size=(80, 4)), index=dids, columns=["R", "H", "F_t", "F_a"])
    labels = pd.Series((rng.random(80) < 0.3).astype(int), index=dids)
    a = rng.choice(dids, 200)
    b = rng.choice(dids, 200)
    pairs = pd.DataFrame({"a": a, "b": b, "CU": rng.integers(0, 3, 200), "CM": rng.integers(0, 3, 200)})
    pairs = pairs[pairs["a"] != pairs["b"]].drop_duplicates(["a", "b"])
    train = dids[:60]
    first = sybilhunter(users, pairs, labels, train, per_class=50)
    flipped = labels.copy()
    flipped[dids[60:]] = 1 - flipped[dids[60:]]
    second = sybilhunter(users, pairs, flipped, train, per_class=50)
    pd.testing.assert_frame_equal(first, second)
