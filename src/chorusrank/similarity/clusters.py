"""
Union-find clustering over verified near-duplicate pairs.

Texts linked by a chain of verified pairs end up in one cluster, the connected components of the pair graph.
"""

from __future__ import annotations

import numpy as np


class UnionFind:
    """
    Disjoint sets with path compression and union by size.

    :param n: int, number of elements
    """

    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, x: int) -> int:
        """
        Root of the set containing x, compressing the path on the way.

        :param x: int, element index
        :returns: int, root index
        """
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return int(root)

    def union(self, a: int, b: int) -> None:
        """
        Merge the sets containing a and b, attaching the smaller under the larger.

        :param a: int, element index
        :param b: int, element index
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def labels(self) -> np.ndarray:
        """
        Component id per element.

        :returns: numpy int array, ids numbered from zero
        """
        roots = np.array([self.find(i) for i in range(len(self.parent))])
        return np.unique(roots, return_inverse=True)[1]


def cluster_pairs(n: int, pairs) -> np.ndarray:
    """
    Connected components of n elements under the given pairs.

    :param n: int, number of elements
    :param pairs: iterable of tuples whose first two values are element indices
    :returns: numpy int array, component id per element
    """
    uf = UnionFind(n)
    for p in pairs:
        uf.union(p[0], p[1])
    return uf.labels()
