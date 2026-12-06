"""
Locality sensitive hashing (LSH) by banding, from scratch.

Each signature is cut into bands of rows values. Texts whose signatures match exactly on any band
land in the same bucket and become candidate pairs. A pair with Jaccard s becomes a candidate with
probability 1 - (1 - s^rows)^bands, the S-curve, so similar pairs are found without comparing all pairs.
"""

from __future__ import annotations

import numpy as np

from .minhash import jaccard


def s_curve(s, bands: int, rows: int):
    """
    Probability that a pair with Jaccard s shares at least one bucket.

    :param s: float or numpy array, Jaccard similarity
    :param bands: int, number of bands
    :param rows: int, signature values per band
    :returns: float or numpy array, candidate probability
    """
    return 1.0 - (1.0 - np.asarray(s, dtype=float) ** rows) ** bands


def approx_threshold(bands: int, rows: int) -> float:
    """
    Jaccard value where the S-curve rises most steeply.

    :param bands: int, number of bands
    :param rows: int, signature values per band
    :returns: float, approximate threshold (1/bands)^(1/rows)
    """
    return (1.0 / bands) ** (1.0 / rows)


def choose_params(threshold: float, num_perm: int = 128, fp_weight: float = 0.1, fn_weight: float = 0.9):
    """
    Pick the band layout whose S-curve best separates pairs above and below the threshold.
    Misses are weighted more because every candidate is verified with exact Jaccard anyway.

    :param threshold: float, target Jaccard similarity
    :param num_perm: int, signature length
    :param fp_weight: float, weight on candidates below the threshold
    :param fn_weight: float, weight on missed pairs above the threshold
    :returns: (int, int), bands and rows
    """
    grid = np.linspace(0, 1, 1001)
    below, above = grid < threshold, grid >= threshold
    best, best_cost = None, np.inf
    for rows in (r for r in range(1, num_perm + 1) if num_perm % r == 0):
        bands = num_perm // rows
        p = s_curve(grid, bands, rows)
        cost = fp_weight * np.trapezoid(p[below], grid[below]) + fn_weight * np.trapezoid(1 - p[above], grid[above])
        if cost < best_cost:
            best, best_cost = (bands, rows), cost
    return best


class LSHIndex:
    """
    Banding index over a signature matrix.

    :param bands: int, number of bands
    :param rows: int, signature values per band
    :param max_bucket: int, buckets larger than this are skipped and logged in skipped_buckets
    """

    def __init__(self, bands: int, rows: int, max_bucket: int = 500):
        self.bands, self.rows, self.max_bucket = bands, rows, max_bucket
        self.skipped_buckets: list[tuple[int, int]] = []

    def buckets(self, sig: np.ndarray):
        """
        Group texts that share a band. Each band slice is viewed as one opaque key so numpy can group it.

        :param sig: numpy array, signatures, shape n_texts by bands*rows
        :returns: generator of numpy int arrays, text indices sharing a bucket
        """
        if sig.shape[1] != self.bands * self.rows:
            raise ValueError("signature length must equal bands times rows")
        self.skipped_buckets = []
        key_type = np.dtype((np.void, sig.dtype.itemsize * self.rows))
        for band in range(self.bands):
            block = np.ascontiguousarray(sig[:, band * self.rows:(band + 1) * self.rows])
            _, inverse, counts = np.unique(block.view(key_type).ravel(), return_inverse=True, return_counts=True)
            order = np.argsort(inverse, kind="stable")
            starts = np.cumsum(np.concatenate(([0], counts[:-1])))
            for g in np.flatnonzero(counts >= 2):
                if counts[g] > self.max_bucket:
                    self.skipped_buckets.append((band, int(counts[g])))
                    continue
                yield order[starts[g]:starts[g] + counts[g]]

    def candidate_pairs(self, sig: np.ndarray) -> set[tuple[int, int]]:
        """
        All pairs of texts that share at least one bucket.

        :param sig: numpy array, signatures, shape n_texts by bands*rows
        :returns: set of (int, int), index pairs with the smaller index first
        """
        pairs = set()
        for members in self.buckets(sig):
            m = np.sort(members).tolist()
            pairs.update((m[i], m[j]) for i in range(len(m)) for j in range(i + 1, len(m)))
        return pairs


def verify_pairs(pairs, shingle_sets: list[set], threshold: float) -> list[tuple[int, int, float]]:
    """
    Keep candidate pairs whose exact Jaccard reaches the threshold, which removes every false positive.

    :param pairs: iterable of (int, int), candidate index pairs
    :param shingle_sets: list of set, shingle ids per text
    :param threshold: float, minimum Jaccard similarity
    :returns: list of (int, int, float), verified pairs with their Jaccard
    """
    out = []
    for i, j in pairs:
        s = jaccard(shingle_sets[i], shingle_sets[j])
        if s >= threshold:
            out.append((i, j, s))
    return out
