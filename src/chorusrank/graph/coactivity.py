"""
Temporal co-activity graph of accounts.

Two accounts are linked when they post the same thing at nearly the same time. The same thing is a
near-duplicate text, meaning both posts fall in one near-duplicate cluster, the same link, or the same
target account mentioned, replied to, or quoted. Nearly the same time means within a window such as
300 seconds. One shared item synchronized within the window is one co-action. Links and targets shared
by many accounts carry little evidence, so they are weighted by inverse document frequency (IDF).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .louvain import WeightedGraph, best_louvain

def sync_pairs(items: pd.DataFrame, window: float, max_group: int = 1000) -> tuple[pd.DataFrame, list]:
    """
    Pairs of accounts that posted the same item within the window. Each item group is sorted by time
    and scanned with a sliding window, so only nearby posts are compared.

    :param items: DataFrame, needs item, did, ts with ts in seconds
    :param window: float, maximum gap in seconds
    :param max_group: int, items posted more often than this are skipped
    :returns: (DataFrame, list), distinct rows of a, b, item with a < b, and the skipped items
    """
    out, skipped = set(), []
    for item, g in items.groupby("item", sort=False):
        if g["did"].nunique() < 2:
            continue
        if len(g) > max_group:
            skipped.append(item)
            continue
        g = g.sort_values("ts")
        dids, ts = g["did"].to_numpy(), g["ts"].to_numpy()
        for i in range(len(ts)):
            j = i + 1
            while j < len(ts) and ts[j] - ts[i] <= window:
                if dids[i] != dids[j]:
                    a, b = sorted((dids[i], dids[j]))
                    out.add((a, b, item))
                j += 1
    return pd.DataFrame(sorted(out), columns=["a", "b", "item"]), skipped


ITEM_KINDS = {"nd": False, "link": True, "target": True}


def _timed(df: pd.DataFrame, ts: pd.Series) -> pd.DataFrame:
    """
    Attach post times to an item table and drop rows without a time.

    :param df: DataFrame, needs event_id, did, item
    :param ts: Series, seconds since epoch indexed by event_id
    :returns: DataFrame, event_id, did, item, ts with one row per post and item
    """
    df = df.dropna(subset=["item"]).drop_duplicates(["event_id", "item"])
    return df.assign(ts=df["event_id"].map(ts)).dropna(subset=["ts"])[["event_id", "did", "item", "ts"]]


def item_tables(sim_posts: pd.DataFrame, posts: pd.DataFrame, entities: pd.DataFrame,
                interactions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Timed items per post, one table per kind. nd is the near-duplicate cluster, link a canonical link,
    and target an account the post mentions, replies to, quotes, or reposts. Self targets are dropped,
    so an account replying to its own thread does not count.

    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param posts: DataFrame, chorusrank.preprocess posts with event_id and corrected ts
    :param entities: DataFrame, chorusrank.preprocess post_entities with event_id, did, entity_type, value
    :param interactions: DataFrame, chorusrank.preprocess interactions with event_id, src_did, dst_did, is_self
    :returns: dict of str to DataFrame, item tables with event_id, did, item, ts
    """
    ts = posts.set_index("event_id")["ts"].dropna().dt.as_unit("ns").astype("int64") / 1e9
    links = entities.loc[entities["entity_type"] == "url", ["event_id", "did", "value"]]
    targets = interactions.loc[~interactions["is_self"], ["event_id", "src_did", "dst_did"]]
    return {
        "nd": _timed(sim_posts.rename(columns={"nd_cluster": "item"}), ts),
        "link": _timed(links.rename(columns={"value": "item"}), ts),
        "target": _timed(targets.rename(columns={"src_did": "did", "dst_did": "item"}), ts),
    }


def idf_weights(items: pd.DataFrame, n_accounts: int) -> pd.Series:
    """
    Inverse document frequency of each item over accounts, divided by its largest possible value so it lies
    in 0 to 1. An item used by two accounts scores near 1 and an item used by everyone scores 0.

    :param items: DataFrame, needs item, did
    :param n_accounts: int, accounts in the corpus
    :returns: Series, weight per item
    """
    sharers = items.groupby("item")["did"].nunique()
    return np.log(n_accounts / sharers) / math.log(n_accounts)


def build_edges(items: dict[str, pd.DataFrame], window: float = 300, n_accounts: int | None = None,
                max_group: int = 1000) -> tuple[pd.DataFrame, dict]:
    """
    Weighted account edges from synchronized items of every kind. A synchronized near-duplicate cluster adds 1.
    A synchronized link or target adds its IDF weight, so rare shared links and targets count and popular
    ones barely do.

    :param items: dict of str to DataFrame, item tables keyed by kind in ITEM_KINDS
    :param window: float, maximum gap in seconds
    :param n_accounts: int or None, accounts in the corpus for IDF, accounts seen in items when None
    :param max_group: int, items posted more often than this are skipped
    :returns: (DataFrame, dict), edges with a, b, n_<kind>, w_<kind>, coactions, weight, and skip counts
    """
    n_accounts = n_accounts or pd.concat([t["did"] for t in items.values()]).nunique()
    parts, skips = [], {}
    for kind, table in items.items():
        pairs, skipped = sync_pairs(table, window, max_group)
        skips[f"skipped_{kind}_items"] = len(skipped)
        pairs["w"] = pairs["item"].map(idf_weights(table, n_accounts)) if ITEM_KINDS[kind] else 1.0
        parts.append(pairs.groupby(["a", "b"]).agg(**{f"n_{kind}": ("item", "size"), f"w_{kind}": ("w", "sum")}))
    edges = pd.concat(parts, axis=1).fillna(0).reset_index()
    n_cols = [f"n_{k}" for k in items]
    edges[n_cols] = edges[n_cols].astype(int)
    edges["coactions"] = edges[n_cols].sum(axis=1)
    edges["weight"] = edges[[f"w_{k}" for k in items]].sum(axis=1)
    return edges, skips


def min_coaction_filter(edges: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """
    Keep edges with at least k co-actions, which drops one-off coincidences.

    :param edges: DataFrame, edges with coactions
    :param k: int, minimum co-actions
    :returns: DataFrame, kept edges
    """
    return edges[edges["coactions"] >= k].reset_index(drop=True)


def disparity_filter(edges: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """
    Serrano, Boguna and Vespignani backbone. An edge is kept when its weight is a surprisingly large
    share of either endpoint's total weight compared with a uniform split, with significance alpha.
    A degree one endpoint cannot be tested, so the other endpoint decides, and an isolated pair is kept.

    :param edges: DataFrame, edges with a, b, weight
    :param alpha: float, significance level
    :returns: DataFrame, kept edges
    """
    both = pd.concat([edges[["a", "weight"]].rename(columns={"a": "n"}), edges[["b", "weight"]].rename(columns={"b": "n"})])
    strength = both.groupby("n")["weight"].sum()
    degree = both.groupby("n").size()

    def pval(node):
        k = edges[node].map(degree)
        p = edges["weight"] / edges[node].map(strength)
        return np.where(k > 1, (1 - p) ** (k - 1), 1.0)

    isolated_pair = (edges["a"].map(degree) == 1) & (edges["b"].map(degree) == 1)
    keep = (np.minimum(pval("a"), pval("b")) < alpha) | isolated_pair
    return edges[keep].reset_index(drop=True)


def graph_summary(edges: pd.DataFrame) -> dict:
    """
    Size, component, and degree statistics of an edge list.

    :param edges: DataFrame, edges with a, b
    :returns: dict, nodes, edges, components, largest component, degree quantiles
    """
    from ..similarity.clusters import cluster_pairs

    nodes = pd.Index(pd.unique(pd.concat([edges["a"], edges["b"]])))
    if len(nodes) == 0:
        return {"nodes": 0, "edges": 0}
    ia, ib = nodes.get_indexer(edges["a"]), nodes.get_indexer(edges["b"])
    comp = np.bincount(cluster_pairs(len(nodes), zip(ia, ib)))
    degree = np.bincount(np.concatenate([ia, ib]), minlength=len(nodes))
    return {
        "nodes": len(nodes), "edges": len(edges), "components": len(comp), "largest_component": int(comp.max()),
        "components_size_2": int((comp == 2).sum()), "components_size_10_plus": int((comp >= 10).sum()),
        "degree_median": float(np.median(degree)), "degree_p90": float(np.quantile(degree, 0.9)), "degree_max": int(degree.max()),
    }


def louvain_on_edges(edges, weight: str = "weight", seeds=range(10)):
    """
    Louvain communities of an edge table, keeping the partition with the highest modularity over the seeds.

    :param edges: DataFrame, edges with a, b and a weight column
    :param weight: str, column used as edge weight
    :param seeds: iterable of int, seeds to try
    :returns: (DataFrame, float), did, community, community_size per account, and the modularity
    """
    nodes = pd.Index(pd.unique(pd.concat([edges["a"], edges["b"]])))
    g = WeightedGraph.from_edges(len(nodes), nodes.get_indexer(edges["a"]), nodes.get_indexer(edges["b"]),
                                 edges[weight].to_numpy(float))
    labels, q = best_louvain(g, seeds=seeds)
    comm = pd.DataFrame({"did": nodes, "community": labels})
    comm["community_size"] = comm.groupby("community")["did"].transform("size")
    return comm, q
