"""
Permutation test for whether a cluster of accounts posted in tighter sync than chance.

A cluster is a set of posts, for example one near-duplicate cluster or the shared posts of one Louvain
community. Its statistic is the median time gap between posts of different accounts that share an item.
The null keeps every post's text, topic family, and day but shuffles post times among posts of the same
family and day, so ordinary daily and topical rhythms are kept and only the fine timing is broken. The
p-value is the share of shuffles whose median gap is as small as the observed one, and Benjamini-Hochberg
adjusts the p-values for the many clusters tested.

Also holds the Rodriguez Farres et al. synchrony rule, used as a simple baseline. Three accounts are
flagged when every pair of them shared at least four items within twenty minutes.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ..topics import family
from .coactivity import build_edges


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg adjusted p-values, called q-values. Rejecting every cluster with q below alpha keeps
    the expected share of false discoveries below alpha.

    :param p: numpy array, p-values
    :returns: numpy array, q-values in the input order
    """
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = np.empty(n)
    out[order] = q
    return out


def segment_median(values: np.ndarray, segments: np.ndarray, n_segments: int) -> np.ndarray:
    """
    Median of values within each segment.

    :param values: numpy array, values
    :param segments: numpy int array, segment id per value, every id in 0 to n_segments minus 1 present
    :param n_segments: int, number of segments
    :returns: numpy array, median per segment
    """
    order = np.lexsort((values, segments))
    v = values[order]
    counts = np.bincount(segments, minlength=n_segments)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return (v[starts + (counts - 1) // 2] + v[starts + counts // 2]) / 2


class StratumShuffler:
    """
    Shuffles post times within strata, here one stratum per topic family and day.

    :param ts: numpy array, post times in seconds
    :param strata: numpy int array, stratum id per post
    :param seed: int, random seed
    """

    def __init__(self, ts: np.ndarray, strata: np.ndarray, seed: int = 881):
        self.ts, self.strata = np.asarray(ts, dtype=float), np.asarray(strata)
        self.slots = np.argsort(self.strata, kind="stable")
        self.rng = np.random.default_rng(seed)

    def shuffle(self) -> np.ndarray:
        """
        One random permutation of the times that keeps every time in its stratum.

        :returns: numpy array, shuffled times aligned with the posts
        """
        order = np.lexsort((self.rng.random(len(self.ts)), self.strata))
        out = np.empty_like(self.ts)
        out[self.slots] = self.ts[order]
        return out


def gap_pairs(rows: pd.DataFrame, max_pairs: int = 2000, seed: int = 881) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Post pairs whose time gaps define each cluster's statistic. A pair is two posts of different accounts
    in the same cluster with the same item. Large clusters are sampled down to max_pairs pairs.

    :param rows: DataFrame, cluster as ints 0 to K minus 1, did, item, pos as the post index into the time array
    :param max_pairs: int, most pairs kept per cluster
    :param seed: int, sampling seed
    :returns: (numpy array, numpy array, numpy array), first post index, second post index, cluster id
    """
    rng = np.random.default_rng(seed)
    out_i, out_j, out_c = [], [], []
    for cluster, g in rows.groupby("cluster", sort=True):
        pi, pj = [], []
        for _, h in g.groupby("item", sort=False):
            pos, did = h["pos"].to_numpy(), h["did"].to_numpy()
            n = len(pos)
            if n * (n - 1) // 2 <= max_pairs:
                i, j = np.triu_indices(n, 1)
            else:
                i, j = rng.integers(0, n, 3 * max_pairs), rng.integers(0, n, 3 * max_pairs)
            keep = did[i] != did[j]
            pi.append(pos[i[keep]])
            pj.append(pos[j[keep]])
        pi, pj = np.concatenate(pi), np.concatenate(pj)
        if len(pi) > max_pairs:
            pick = rng.choice(len(pi), max_pairs, replace=False)
            pi, pj = pi[pick], pj[pick]
        out_i.append(pi)
        out_j.append(pj)
        out_c.append(np.full(len(pi), cluster))
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_c)


def permutation_test(rows: pd.DataFrame, shuffler: StratumShuffler, n_perm: int = 1000,
                     max_pairs: int = 2000) -> pd.DataFrame:
    """
    Observed median gap and permutation p-value of every cluster. Clusters without a cross-account pair
    must be removed beforehand. The p-value adds one to numerator and denominator so it is never zero.

    :param rows: DataFrame, cluster as ints 0 to K minus 1, did, item, pos
    :param shuffler: StratumShuffler, post times and strata
    :param n_perm: int, number of shuffles
    :param max_pairs: int, most pairs kept per cluster
    :returns: DataFrame, cluster, n_pairs, median_gap_s, null_median_gap_s, p, q
    """
    pi, pj, cl = gap_pairs(rows, max_pairs)
    k = int(cl.max()) + 1
    obs = segment_median(np.abs(shuffler.ts[pi] - shuffler.ts[pj]), cl, k)
    hits, null_sum = np.zeros(k), np.zeros(k)
    for _ in range(n_perm):
        t = shuffler.shuffle()
        null = segment_median(np.abs(t[pi] - t[pj]), cl, k)
        hits += null <= obs
        null_sum += null
    p = (1 + hits) / (1 + n_perm)
    return pd.DataFrame({"cluster": np.arange(k), "n_pairs": np.bincount(cl, minlength=k), "median_gap_s": obs,
                         "null_median_gap_s": null_sum / n_perm, "p": p, "q": bh_adjust(p)})


def select_testable(rows: pd.DataFrame, min_accounts: int = 2) -> pd.DataFrame:
    """
    Keep items shared by at least two accounts of a cluster and clusters with at least min_accounts such
    accounts, then renumber clusters 0 to K minus 1. The old id is kept as cluster_key.

    :param rows: DataFrame, cluster, did, item, pos
    :param min_accounts: int, fewest accounts a cluster needs
    :returns: DataFrame, rows with cluster renumbered and cluster_key
    """
    shared = rows.groupby(["cluster", "item"])["did"].transform("nunique") >= 2
    rows = rows[shared]
    big = rows.groupby("cluster")["did"].transform("nunique") >= min_accounts
    rows = rows[big].rename(columns={"cluster": "cluster_key"})
    rows["cluster"] = pd.factorize(rows["cluster_key"], sort=True)[0]
    return rows


def post_strata(posts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Post times in seconds and the stratum of each post, one stratum per topic family and UTC day.

    :param posts: DataFrame, needs ts as UTC datetime and query_tag, posts without ts must be dropped first
    :returns: (numpy array, numpy array), times in seconds and stratum ids aligned with posts
    """
    key = family(posts["query_tag"]) + "|" + posts["ts"].dt.strftime("%Y-%m-%d")
    return posts["ts"].dt.as_unit("ns").astype("int64").to_numpy() / 1e9, pd.factorize(key)[0]


def nd_rows(sim_posts: pd.DataFrame, pos: pd.Series) -> pd.DataFrame:
    """
    Test rows for near-duplicate clusters, where the cluster itself is the shared item.

    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param pos: Series, post index into the time array keyed by event_id
    :returns: DataFrame, cluster, did, item, pos
    """
    df = sim_posts.assign(pos=sim_posts["event_id"].map(pos)).dropna(subset=["pos"])
    return pd.DataFrame({"cluster": df["nd_cluster"], "did": df["did"], "item": df["nd_cluster"],
                         "pos": df["pos"].astype(int)})


def community_rows(items: dict[str, pd.DataFrame], communities: pd.DataFrame, pos: pd.Series,
                   min_size: int = 3) -> pd.DataFrame:
    """
    Test rows for Louvain communities. Every timed item of a member is a row, tagged with its kind so
    items of different kinds never match.

    :param items: dict of str to DataFrame, item tables from item_tables
    :param communities: DataFrame, did, community, community_size
    :param pos: Series, post index into the time array keyed by event_id
    :param min_size: int, smallest community tested
    :returns: DataFrame, cluster, did, item, pos
    """
    member = communities[communities["community_size"] >= min_size].set_index("did")["community"]
    parts = [t.assign(item=kind + ":" + t["item"].astype(str)) for kind, t in items.items()]
    df = pd.concat(parts)
    df = df.assign(cluster=df["did"].map(member), pos=df["event_id"].map(pos)).dropna(subset=["cluster", "pos"])
    return df.astype({"cluster": int, "pos": int})[["cluster", "did", "item", "pos"]]


def synchrony_baseline(items: dict[str, pd.DataFrame], window: float = 1200, min_items: int = 4,
                       n_accounts: int | None = None) -> pd.DataFrame:
    """
    Rodriguez Farres et al. rule. Two accounts are tied when they shared at least min_items items within
    the window, and an account is flagged when it closes a triangle of three tied accounts.

    :param items: dict of str to DataFrame, item tables from item_tables
    :param window: float, maximum gap in seconds, twenty minutes by default
    :param min_items: int, fewest shared items for a tie
    :param n_accounts: int or None, accounts in the corpus for IDF
    :returns: DataFrame, did and triangles for every flagged account
    """
    edges, _ = build_edges(items, window, n_accounts)
    ties = edges[edges["coactions"] >= min_items]
    adj = defaultdict(set)
    for a, b in zip(ties["a"], ties["b"]):
        adj[a].add(b)
        adj[b].add(a)
    triangles = defaultdict(int)
    for a, b in zip(ties["a"], ties["b"]):
        for c in adj[a] & adj[b]:
            for x in (a, b, c):
                triangles[x] += 1
    out = pd.DataFrame({"did": list(triangles), "triangles": [v // 3 for v in triangles.values()]})
    return out.sort_values("did").reset_index(drop=True)
