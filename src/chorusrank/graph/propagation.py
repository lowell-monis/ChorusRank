"""
ChorusRank propagation. Each account starts from a prior risk, here a classifier's out-of-fold score, and
repeatedly mixes in the average risk of its co-activity neighbours.

r = alpha * P r + (1 - alpha) * s

s is the prior, P the neighbour averaging matrix with row u holding u's edge weights divided by their sum,
and alpha how much neighbours count. The repeated update converges to r = (1 - alpha) (I - alpha P)^-1 s,
the same fixed point as label propagation in the graph classification lecture and Zhou et al. (2004).
An account without neighbours keeps its prior. Only scipy sparse matrices and numpy are used.

Strong links follow Effendy et al. (2017) as used in SybilHunter. An edge is kept when its two accounts
share a neighbour or acted together at least twice, which drops one-off coincidences. Edge weights are
either the co-activity weight or the pair model's probability that both accounts share a label (pairs.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def averaging_matrix(n: int, a: np.ndarray, b: np.ndarray, w: np.ndarray) -> sp.csr_matrix:
    """
    Row-normalized weighted adjacency matrix of an undirected graph. Rows of isolated nodes are zero.

    :param n: int, number of nodes
    :param a: numpy int array, first endpoint of each edge
    :param b: numpy int array, second endpoint of each edge
    :param w: numpy array, edge weights
    :returns: scipy csr matrix, n by n
    """
    W = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()
    strength = np.asarray(W.sum(axis=1)).ravel()
    inv = np.divide(1.0, strength, out=np.zeros(n), where=strength > 0)
    return sp.diags(inv) @ W


def propagate(P: sp.csr_matrix, prior: np.ndarray, alpha: float = 0.85, tol: float = 1e-8,
              max_iter: int = 200) -> np.ndarray:
    """
    Iterate r = alpha P r + (1 - alpha) s until the change is below tol. Isolated nodes are left at their
    prior instead of being shrunk, since their rows of P are zero.

    :param P: scipy csr matrix, averaging matrix
    :param prior: numpy array, prior risk s
    :param alpha: float, weight of the neighbours, 0 returns the prior
    :param tol: float, stop when the summed absolute change is below this
    :param max_iter: int, most iterations
    :returns: numpy array, propagated risk
    """
    isolated = np.asarray(P.sum(axis=1)).ravel() == 0
    keep = np.where(isolated, 1.0, 1 - alpha)
    r = prior.astype(float).copy()
    for _ in range(max_iter):
        new = alpha * (P @ r) * ~isolated + keep * prior
        if np.abs(new - r).sum() < tol:
            return new
        r = new
    return r


def closed_form(P: sp.csr_matrix, prior: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """
    Exact fixed point (1 - alpha) (I - alpha P)^-1 s for a graph without isolated nodes, used to check propagate.

    :param P: scipy csr matrix, averaging matrix
    :param prior: numpy array, prior risk
    :param alpha: float, weight of the neighbours
    :returns: numpy array, propagated risk
    """
    n = P.shape[0]
    return (1 - alpha) * sp.linalg.spsolve((sp.identity(n, format="csc") - alpha * P).tocsc(), prior)


def walk(P: sp.csr_matrix, start: np.ndarray, steps: int) -> np.ndarray:
    """
    SybilHunter's propagation without restart. Each step replaces every account's risk with the weighted
    average of its neighbours' risk, for a fixed number of steps, starting from the prior. Isolated accounts
    keep their starting value.

    :param P: scipy csr matrix, averaging matrix
    :param start: numpy array, starting risk
    :param steps: int, number of steps, SybilHunter uses about log n
    :returns: numpy array, risk after the steps
    """
    isolated = np.asarray(P.sum(axis=1)).ravel() == 0
    r = start.astype(float).copy()
    for _ in range(steps):
        r = np.where(isolated, start, P @ r)
    return r


def averaging_for(scores: pd.Series, edges: pd.DataFrame, weight: str | None = "weight",
                  confirmed: bool = True) -> sp.csr_matrix:
    """
    Averaging matrix over the accounts of a score series.

    :param scores: Series, one value per account indexed by did
    :param edges: DataFrame, co-activity edges
    :param weight: str or None, edge column used as weight, None makes every edge count 1
    :param confirmed: bool, keep only confirmed links
    :returns: scipy csr matrix, averaging matrix in the order of scores
    """
    e = confirmed_links(edges) if confirmed else edges
    e = e[e["a"].isin(scores.index) & e["b"].isin(scores.index)]
    idx = pd.Series(np.arange(len(scores)), index=scores.index)
    w = e[weight].to_numpy() if weight else np.ones(len(e))
    return averaging_matrix(len(scores), e["a"].map(idx).to_numpy(), e["b"].map(idx).to_numpy(), w)


def confirmed_links(edges: pd.DataFrame, min_coactions: int = 2) -> pd.DataFrame:
    """
    Confirmed links, the links whose two accounts acted together at least min_coactions times or are both linked
    to a third account, so one-off coincidences are dropped.

    :param edges: DataFrame, edges with a, b, coactions
    :param min_coactions: int, co-actions that keep an edge without a shared neighbour
    :returns: DataFrame, kept edges
    """
    nbrs = pd.concat([edges[["a", "b"]], edges[["b", "a"]].rename(columns={"b": "a", "a": "b"})])
    sets = nbrs.groupby("a")["b"].agg(set)
    shared = [len(sets[a] & sets[b]) > 0 for a, b in zip(edges["a"], edges["b"])]
    return edges[np.array(shared) | (edges["coactions"] >= min_coactions)].reset_index(drop=True)


VARIANTS = {"confirmed_links_unweighted": {"weight": None, "confirmed": True},
            "all_links_weighted": {"weight": "weight", "confirmed": False},
            "confirmed_links_weighted": {"weight": "weight", "confirmed": True},
            "confirmed_links_pair_model_removals": {"weight": "pair_score", "confirmed": True},
            "confirmed_links_pair_model_gold": {"weight": "gold_pair_score", "confirmed": True}}
ALPHAS = [0.5, 0.7, 0.85, 0.95]
BASELINES = ["classifier_alone", "graph_alone", "sybilhunter_walk"]
LABELS = {"classifier_alone": "classifier alone", "graph_alone": "graph alone", "sybilhunter_walk": "SybilHunter walk",
          "confirmed_links_unweighted": "confirmed links, unweighted", "all_links_weighted": "all links, weighted",
          "confirmed_links_weighted": "confirmed links, weighted",
          "confirmed_links_pair_model_removals": "confirmed links, pair model (removals)",
          "confirmed_links_pair_model_gold": "confirmed links, pair model (gold)"}


def usable_variants(edges: pd.DataFrame) -> dict:
    """
    The variants whose edge weight column is present, so the two pair model variants are skipped until pair scores
    exist.

    :param edges: DataFrame, co-activity edges
    :returns: dict, variant name to options
    """
    return {k: v for k, v in VARIANTS.items() if v["weight"] is None or v["weight"] in edges}


def propagate_scores(scores: pd.Series, edges: pd.DataFrame, alpha: float = 0.85, weight: str | None = "weight",
                     confirmed: bool = True) -> pd.Series:
    """
    Propagate account scores over the co-activity graph.

    :param scores: Series, prior score per account indexed by did
    :param edges: DataFrame, co-activity edges with a, b, weight, coactions
    :param alpha: float, weight of the neighbours
    :param weight: str or None, edge column used as weight, None makes every edge count 1
    :param confirmed: bool, keep only confirmed links
    :returns: Series, propagated score per account
    """
    P = averaging_for(scores, edges, weight, confirmed)
    return pd.Series(propagate(P, scores.to_numpy(), alpha), index=scores.index)
