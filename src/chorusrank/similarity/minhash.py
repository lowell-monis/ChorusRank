"""
MinHash from scratch.

MinHash compresses a set of shingle ids into a short signature. Each of num_perm hash functions
h(x) = (a*x + b) mod p is applied to every id and the minimum is kept. Two sets agree in a signature
position with probability equal to their Jaccard similarity, so the fraction of agreeing positions
estimates it.
"""

from __future__ import annotations

import numpy as np

from .shingling import PRIME


def jaccard(a: set, b: set) -> float:
    """
    Exact Jaccard similarity, the size of the intersection over the size of the union.

    :param a: set, first shingle set
    :param b: set, second shingle set
    :returns: float, similarity in 0 to 1, 1 when both sets are empty
    """
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def estimate_jaccard(sig1: np.ndarray, sig2: np.ndarray) -> float:
    """
    Jaccard similarity estimated from two MinHash signatures.

    :param sig1: numpy array, first signature
    :param sig2: numpy array, second signature
    :returns: float, fraction of positions where the signatures agree
    """
    return float(np.mean(sig1 == sig2))


class MinHasher:
    """
    Builds MinHash signatures. With p = 2^31 - 1 and ids below p every product a*x fits in uint64,
    so no overflow handling is needed.

    :param num_perm: int, number of hash functions, which is the signature length
    :param seed: int, random seed for the hash coefficients
    """

    def __init__(self, num_perm: int = 128, seed: int = 881):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)

    def _hash(self, ids: np.ndarray) -> np.ndarray:
        """
        Apply every hash function to every id.

        :param ids: numpy uint64 array, shingle ids
        :returns: numpy uint64 array, shape num_perm by len(ids)
        """
        return (self.a[:, None] * ids[None, :] + self.b[:, None]) % PRIME

    def signature(self, ids: np.ndarray) -> np.ndarray:
        """
        Signature of one shingle set.

        :param ids: numpy uint64 array, shingle ids of one text
        :returns: numpy uint32 array, length num_perm
        """
        return self.signatures([ids])[0]

    def signatures(self, id_sets: list[np.ndarray], chunk: int = 50_000) -> np.ndarray:
        """
        Signatures of many shingle sets. Sets are concatenated in chunks and the minimum is taken per set,
        which avoids a Python loop over documents.

        :param id_sets: list of numpy uint64 arrays, shingle ids per text, none empty
        :param chunk: int, approximate number of ids hashed at once, bounds memory
        :returns: numpy uint32 array, shape len(id_sets) by num_perm
        """
        if any(len(s) == 0 for s in id_sets):
            raise ValueError("cannot MinHash an empty shingle set")
        sig = np.empty((len(id_sets), self.num_perm), dtype=np.uint32)
        for start, stop in _chunks([len(s) for s in id_sets], chunk):
            block = id_sets[start:stop]
            offsets = np.cumsum([0] + [len(s) for s in block[:-1]])
            vals = self._hash(np.concatenate(block))
            sig[start:stop] = np.minimum.reduceat(vals, offsets, axis=1).T
        return sig


def _chunks(lengths: list[int], budget: int):
    """
    Split consecutive items into ranges whose total length stays within a budget.
    An item longer than the budget gets a range of its own.

    :param lengths: list of int, length of each item
    :param budget: int, maximum total length per range
    :returns: generator of (int, int), start and stop indices
    """
    start, total = 0, 0
    for i, n in enumerate(lengths):
        if total and total + n > budget:
            yield start, i
            start, total = i, 0
        total += n
    if start < len(lengths):
        yield start, len(lengths)
