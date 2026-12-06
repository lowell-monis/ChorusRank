"""
Temporal co-activity graph of accounts.

Two accounts are linked when they post the same thing at nearly the same time. The same thing is
either a near-duplicate text, meaning both posts fall in one near-duplicate cluster, or the same
link. Nearly the same time means within a window such as 300 seconds. One shared text or link
synchronized within the window is one co-action. Links shared by many accounts carry little
evidence, so each link is weighted by its inverse document frequency (IDF).
"""

from __future__ import annotations

import json
import math
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd

HOST_ALIASES = {"youtu.be": "youtube.com", "twitter.com": "x.com", "m.youtube.com": "youtube.com"}
TRACKING_PARAMS = {"fbclid", "gclid", "ref", "ref_src", "si", "igshid"}


def canonical_url(url: str) -> str | None:
    """
    Reduce a link to a canonical form so trivial variants match. Lowercases the host, drops www,
    tracking parameters, fragments, and trailing slashes, and maps host aliases.

    :param url: str, raw link
    :returns: str or None, canonical link, None for bare domains or unparsable input
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = parts.netloc.lower().removeprefix("www.")
    host = HOST_ALIASES.get(host, host)
    path = parts.path.rstrip("/")
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query)
                       if not (k.lower().startswith("utm_") or k.lower() in TRACKING_PARAMS)])
    if not host or (not path and not query):
        return None
    return urlunsplit(("https", host, path, query, ""))


def corrected_times(events: pd.DataFrame, ahead: str = "5min", behind: str = "1D") -> pd.DataFrame:
    """
    Post times with backdated or future createdAt values replaced by the server indexedAt time.
    createdAt is set by the client and can be faked, indexedAt is when Bluesky saw the post.

    :param events: DataFrame, needs event_id, created_at, raw_payload as a JSON string
    :param ahead: str, createdAt later than indexedAt by more than this is replaced
    :param behind: str, createdAt earlier than indexedAt by more than this is replaced
    :returns: DataFrame, event_id, t as UTC datetime, ts_corrected as bool
    """
    created = pd.to_datetime(events["created_at"], utc=True, format="ISO8601", errors="coerce")
    indexed = pd.to_datetime(events["raw_payload"].map(_indexed_at), utc=True, format="ISO8601", errors="coerce")
    bad = indexed.notna() & ((created > indexed + pd.Timedelta(ahead)) | (created < indexed - pd.Timedelta(behind)) | created.isna())
    return pd.DataFrame({"event_id": events["event_id"], "t": created.where(~bad, indexed),
                         "ts_corrected": bad}).reset_index(drop=True)


def _indexed_at(raw) -> str | None:
    """
    indexedAt field of a raw post payload.

    :param raw: str or dict or None, raw payload
    :returns: str or None, ISO time
    """
    if isinstance(raw, str):
        raw = json.loads(raw)
    return raw.get("indexedAt") if isinstance(raw, dict) else None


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


def item_tables(sim_posts: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Timed near-duplicate and link items per post.

    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param events: DataFrame, snapshot events with event_id, created_at, raw_payload, urls
    :returns: (DataFrame, DataFrame), near-duplicate items and link items, each with item, did, ts
    """
    times = corrected_times(events).set_index("event_id")
    ts = times["t"].astype("int64") / 1e9
    nd = sim_posts[["event_id", "did", "nd_cluster"]].rename(columns={"nd_cluster": "item"})
    nd = nd.assign(ts=nd["event_id"].map(ts)).dropna(subset=["ts"])
    links = events[["event_id", "did", "urls"]].explode("urls").dropna(subset=["urls"])
    links["item"] = links["urls"].map(canonical_url)
    links = links.dropna(subset=["item"]).drop_duplicates(["event_id", "item"])
    links = links.assign(ts=links["event_id"].map(ts)).dropna(subset=["ts"])[["event_id", "did", "item", "ts"]]
    return nd, links


def build_edges(nd_items: pd.DataFrame, link_items: pd.DataFrame, window: float = 300, max_group: int = 1000) -> tuple[pd.DataFrame, dict]:
    """
    Weighted account edges from synchronized near-duplicates and links.
    Each synchronized near-duplicate cluster adds 1. Each synchronized link adds its IDF divided by the
    largest possible IDF, so a link shared by only two accounts adds about 1 and a common link adds little.

    :param nd_items: DataFrame, near-duplicate items with item, did, ts
    :param link_items: DataFrame, link items with item, did, ts
    :param window: float, maximum gap in seconds
    :param max_group: int, items posted more often than this are skipped
    :returns: (DataFrame, dict), edges with a, b, n_nd, n_link, link_weight, coactions, weight, and skip counts
    """
    nd_pairs, nd_skip = sync_pairs(nd_items, window, max_group)
    link_pairs, link_skip = sync_pairs(link_items, window, max_group)

    n_accounts = pd.concat([nd_items["did"], link_items["did"]]).nunique()
    sharers = link_items.groupby("item")["did"].nunique()
    idf = np.log(n_accounts / sharers) / math.log(n_accounts)
    link_pairs["w"] = link_pairs["item"].map(idf)

    nd_agg = nd_pairs.groupby(["a", "b"]).size().rename("n_nd")
    link_agg = link_pairs.groupby(["a", "b"]).agg(n_link=("item", "size"), link_weight=("w", "sum"))
    edges = pd.concat([nd_agg, link_agg], axis=1).fillna(0).reset_index()
    edges["n_nd"] = edges["n_nd"].astype(int)
    edges["n_link"] = edges["n_link"].astype(int)
    edges["coactions"] = edges["n_nd"] + edges["n_link"]
    edges["weight"] = edges["n_nd"] + edges["link_weight"]
    return edges, {"skipped_nd_items": len(nd_skip), "skipped_link_items": len(link_skip)}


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
