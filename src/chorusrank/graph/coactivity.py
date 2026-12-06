"""
Temporal co-activity graph of accounts.

Two accounts are linked when they post the same thing at nearly the same time. The same thing is a
near-duplicate text, meaning both posts fall in one near-duplicate cluster, the same link, or the same
target account mentioned, replied to, or quoted. Nearly the same time means within a window such as
300 seconds. One shared item synchronized within the window is one co-action. Links and targets shared
by many accounts carry little evidence, so they are weighted by inverse document frequency (IDF).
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


def target_items(events: pd.DataFrame) -> pd.DataFrame:
    """
    Accounts each post is aimed at, meaning mentioned accounts, the author replied to, and the author quoted.
    Self targets are dropped, so threads of an account replying to itself do not count.

    :param events: DataFrame, needs event_id, did, mentions, reply_parent_did, quote_did
    :returns: DataFrame, event_id, did, item with the target DID as item
    """
    mentions = events[["event_id", "did", "mentions"]].explode("mentions").rename(columns={"mentions": "item"})
    replies = events[["event_id", "did", "reply_parent_did"]].rename(columns={"reply_parent_did": "item"})
    quotes = events[["event_id", "did", "quote_did"]].rename(columns={"quote_did": "item"})
    out = pd.concat([mentions, replies, quotes]).dropna(subset=["item"])
    return out[out["item"] != out["did"]]


def item_tables(sim_posts: pd.DataFrame, events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Timed items per post, one table per kind. nd is the near-duplicate cluster, link a canonical link,
    and target an account the post mentions, replies to, or quotes.

    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param events: DataFrame, snapshot posts with event_id, did, created_at, raw_payload, urls, mentions,
        reply_parent_did, quote_did
    :returns: dict of str to DataFrame, item tables with event_id, did, item, ts
    """
    ts = corrected_times(events).set_index("event_id")["t"].astype("int64") / 1e9
    links = events[["event_id", "did", "urls"]].explode("urls")
    links["item"] = links["urls"].map(canonical_url, na_action="ignore")
    return {
        "nd": _timed(sim_posts.rename(columns={"nd_cluster": "item"}), ts),
        "link": _timed(links, ts),
        "target": _timed(target_items(events), ts),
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
