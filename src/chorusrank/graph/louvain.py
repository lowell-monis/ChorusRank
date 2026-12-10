"""
Louvain community detection from scratch.

Modularity Q measures how much more weight falls inside communities than expected if edges were
placed at random with the same node degrees. Louvain raises Q greedily in two alternating phases.
Local moving moves each node to the neighbouring community that raises Q most. Aggregation merges each
community into one node, keeping internal weight as a self loop. The phases repeat until nothing moves.
Only numpy and the standard library are used.
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np


class WeightedGraph:
    """
    Undirected weighted graph as neighbour dictionaries. A self loop of weight w adds 2w to the node degree,
    the same convention as networkx.

    :param n: int, number of nodes
    """

    def __init__(self, n: int):
        self.n = n
        self.adj: list[dict[int, float]] = [defaultdict(float) for _ in range(n)]
        self.loops = np.zeros(n)

    @classmethod
    def from_edges(cls, n: int, u, v, w=None) -> "WeightedGraph":
        """
        Build a graph from parallel edge arrays. Repeated edges add up.

        :param n: int, number of nodes
        :param u: array of int, first endpoints
        :param v: array of int, second endpoints
        :param w: array of float or None, weights, all 1 when None
        :returns: WeightedGraph, the graph
        """
        g = cls(n)
        w = np.ones(len(u)) if w is None else w
        for a, b, x in zip(u, v, w):
            g.add_edge(int(a), int(b), float(x))
        return g

    def add_edge(self, a: int, b: int, w: float) -> None:
        """
        Add weight to an edge, or to a self loop when a equals b.

        :param a: int, endpoint
        :param b: int, endpoint
        :param w: float, weight
        """
        if a == b:
            self.loops[a] += w
        else:
            self.adj[a][b] += w
            self.adj[b][a] += w

    def degrees(self) -> np.ndarray:
        """
        Weighted degree of every node.

        :returns: numpy array, degree per node
        """
        return np.array([sum(self.adj[i].values()) for i in range(self.n)]) + 2 * self.loops

    def total_weight(self) -> float:
        """
        Sum of all edge weights, m in the modularity formula.

        :returns: float, total weight
        """
        return float(self.degrees().sum() / 2)


def modularity(g: WeightedGraph, labels, resolution: float = 1.0) -> float:
    """
    Modularity of a partition, the sum over communities of internal weight over m minus
    resolution times the squared share of total degree.

    :param g: WeightedGraph, the graph
    :param labels: array of int, community per node
    :param resolution: float, larger values favour smaller communities
    :returns: float, modularity Q
    """
    m = g.total_weight()
    if m == 0:
        return 0.0
    deg = g.degrees()
    inside, tot = defaultdict(float), defaultdict(float)
    for i in range(g.n):
        c = labels[i]
        tot[c] += deg[i]
        inside[c] += g.loops[i]
        for j, w in g.adj[i].items():
            if labels[j] == c and j > i:
                inside[c] += w
    return sum(inside[c] / m - resolution * (tot[c] / (2 * m)) ** 2 for c in tot)


def local_moving(g: WeightedGraph, resolution: float, rng: random.Random, tol: float = 1e-10) -> np.ndarray:
    """
    Phase one. Visit nodes in random order and move each to the neighbouring community with the largest
    modularity gain. The gain of putting node i into community c is k_i_c minus resolution times
    tot_c times k_i over 2m, up to a constant factor, where k_i_c is the weight from i into c and tot_c the
    total degree of c. Repeats until a full pass moves nothing.

    :param g: WeightedGraph, the graph
    :param resolution: float, resolution parameter
    :param rng: random.Random, source of the node order
    :param tol: float, smallest gain that counts as an improvement
    :returns: numpy int array, community per node
    """
    deg = g.degrees()
    m2 = deg.sum()
    comm = np.arange(g.n)
    if m2 == 0:
        return comm
    tot = deg.copy()
    order = list(range(g.n))
    moved = True
    while moved:
        moved = False
        rng.shuffle(order)
        for i in order:
            ci, ki = comm[i], deg[i]
            links = defaultdict(float)
            for j, w in g.adj[i].items():
                links[comm[j]] += w
            tot[ci] -= ki
            best, best_gain = ci, links.get(ci, 0.0) - resolution * tot[ci] * ki / m2
            for c, w in links.items():
                gain = w - resolution * tot[c] * ki / m2
                if gain > best_gain + tol:
                    best, best_gain = c, gain
            tot[best] += ki
            if best != ci:
                comm[i] = best
                moved = True
    return np.unique(comm, return_inverse=True)[1]


def aggregate(g: WeightedGraph, comm: np.ndarray) -> WeightedGraph:
    """
    Phase two. Merge each community into one node. Edges between communities add up, and edges inside a
    community become a self loop.

    :param g: WeightedGraph, the graph
    :param comm: numpy int array, community per node numbered from zero
    :returns: WeightedGraph, the community graph
    """
    h = WeightedGraph(int(comm.max()) + 1)
    for i in range(g.n):
        h.loops[comm[i]] += g.loops[i]
        for j, w in g.adj[i].items():
            if j > i:
                h.add_edge(comm[i], comm[j], w)
    return h


def louvain(g: WeightedGraph, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """
    One Louvain run, alternating local moving and aggregation until the partition stops changing.

    :param g: WeightedGraph, the graph
    :param resolution: float, resolution parameter
    :param seed: int, seed for the node order
    :returns: numpy int array, community per original node
    """
    rng = random.Random(seed)
    labels = np.arange(g.n)
    current = g
    while True:
        comm = local_moving(current, resolution, rng)
        if comm.max() + 1 == current.n:
            break
        labels = comm[labels]
        current = aggregate(current, comm)
    return labels


def best_louvain(g: WeightedGraph, resolution: float = 1.0, seeds=range(10)) -> tuple[np.ndarray, float]:
    """
    Run Louvain with several seeds and keep the partition with the highest modularity.

    :param g: WeightedGraph, the graph
    :param resolution: float, resolution parameter
    :param seeds: iterable of int, seeds to try
    :returns: (numpy int array, float), best partition and its modularity
    """
    best, best_q = None, -np.inf
    for s in seeds:
        labels = louvain(g, resolution, s)
        q = modularity(g, labels, resolution)
        if q > best_q:
            best, best_q = labels, q
    return best, best_q

