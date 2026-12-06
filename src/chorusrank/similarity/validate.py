"""
Brute force oracle used only to check the from-scratch LSH. It is not part of the algorithm,
so it may use scipy.
"""

from __future__ import annotations

import random

import numpy as np
from scipy import sparse

from .lsh import LSHIndex


def brute_force_pairs(shingle_sets: list[set], threshold: float) -> set[tuple[int, int]]:
    """
    Every pair with exact Jaccard at or above the threshold. Intersections for all pairs come from
    one sparse matrix product of the text by shingle incidence matrix.

    :param shingle_sets: list of set, shingle ids per text
    :param threshold: float, minimum Jaccard similarity
    :returns: set of (int, int), index pairs with the smaller index first
    """
    vocab: dict[int, int] = {}
    rows, cols = [], []
    for r, s in enumerate(shingle_sets):
        for x in s:
            cols.append(vocab.setdefault(x, len(vocab)))
            rows.append(r)
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(shingle_sets), len(vocab)))
    inter = sparse.triu(X @ X.T, k=1).tocoo()
    sizes = np.asarray(X.sum(axis=1)).ravel()
    jac = inter.data / (sizes[inter.row] + sizes[inter.col] - inter.data)
    keep = jac >= threshold
    return set(zip(inter.row[keep].tolist(), inter.col[keep].tolist()))


def recall(found, truth: set) -> float:
    """
    Share of true pairs that were found.

    :param found: iterable of (int, int), pairs found by LSH
    :param truth: set of (int, int), pairs found by brute force
    :returns: float, recall in 0 to 1, 1 when there are no true pairs
    """
    return len(set(found) & truth) / len(truth) if truth else 1.0


def band_grid(signatures: np.ndarray, shingle_sets: list[set], threshold: float,
              layouts=((64, 2), (32, 4), (16, 8), (8, 16)), sample: int = 5000, seed: int = 0) -> dict:
    """
    Recall and candidate count of several band layouts against brute force on a random sample of texts.

    :param signatures: numpy array, MinHash signature per text
    :param shingle_sets: list of set, shingle ids per text
    :param threshold: float, Jaccard threshold defining true pairs
    :param layouts: iterable of (int, int), bands and rows to try
    :param sample: int, number of texts sampled
    :param seed: int, sampling seed
    :returns: dict, sample size, true pair count, and one row per layout
    """
    idx = sorted(random.Random(seed).sample(range(len(shingle_sets)), min(sample, len(shingle_sets))))
    truth = brute_force_pairs([shingle_sets[i] for i in idx], threshold)
    sig = signatures[idx]
    n_pairs = len(idx) * (len(idx) - 1) / 2
    grid = []
    for bands, rows in layouts:
        cand = LSHIndex(bands, rows, max_bucket=len(idx)).candidate_pairs(sig)
        grid.append({"bands": bands, "rows": rows, "candidates": len(cand),
                     "candidate_fraction": len(cand) / n_pairs, "recall": recall(cand, truth)})
    return {"sample_texts": len(idx), "true_pairs": len(truth), "grid": grid}
