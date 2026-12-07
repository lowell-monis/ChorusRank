"""Time intervals: fixed buckets per account, time slices for evaluation, and
co-activity pairs (two accounts acting on the same target close in time)."""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .config import Config


def add_buckets(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Floor each event's timestamp to the start of its bucket, one column per width."""
    posts = posts.copy()
    for w in cfg.bucket_widths_s:
        posts[f"bucket_{w}s"] = posts["ts"].dt.floor(f"{w}s")
    return posts


def add_time_slices(posts: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Equal-count time slices (T1..Tn) for the "at least three slices"
    evaluation. Boundaries are returned so the split is reproducible."""
    posts = posts.copy()
    n = cfg.n_time_slices
    valid = posts["ts"].dropna().sort_values()
    if valid.empty:
        posts["time_slice"] = None
        return posts, []
    qs = [valid.iloc[min(int(len(valid) * i / n), len(valid) - 1)] for i in range(n)]
    edges = qs + [valid.iloc[-1] + pd.Timedelta(microseconds=1)]
    labels = [f"T{i + 1}" for i in range(n)]
    posts["time_slice"] = pd.cut(posts["ts"], bins=edges, labels=labels, right=False).astype(object)
    bounds = [{"slice": labels[i], "start": str(edges[i]), "end": str(edges[i + 1])} for i in range(n)]
    return posts, bounds


def activity_buckets(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per account, per bucket counts (long format, one block per width)."""
    frames = []
    p = posts.loc[posts["ts"].notna()]
    for w in cfg.bucket_widths_s:
        col = f"bucket_{w}s"
        g = p.groupby(["did", col]).agg(
            n_events=("event_id", "size"),
            n_posts=("is_post", "sum"),
            n_reposts=("is_repost", "sum"),
            n_replies=("is_reply", "sum"),
            n_quotes=("is_quote", "sum"),
            n_deleted=("is_deleted", "sum"),
            n_distinct_content=("content_hash", "nunique"),
        ).reset_index().rename(columns={col: "bucket_start"})
        g.insert(1, "width_s", w)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def _keyed_events(posts: pd.DataFrame, entities: pd.DataFrame, keys) -> pd.DataFrame:
    """Long table of (key_type, key, did, ts) for each co-activity key."""
    frames = []
    p = posts.loc[posts["ts"].notna()]
    colmap = {"content_hash": "content_hash", "repost_target": "reposted_uri",
              "quote_target": "quote_uri", "reply_target": "reply_parent_uri"}
    for k in keys:
        if k in colmap:
            sub = p.loc[p[colmap[k]].notna(), ["did", "ts", colmap[k]]]
            if k == "content_hash":
                sub = sub.loc[p.loc[sub.index, "is_post"]]
            frames.append(pd.DataFrame({"key_type": k, "key": sub[colmap[k]],
                                        "did": sub["did"], "ts": sub["ts"]}))
        elif k in ("url", "domain", "hashtag"):
            sub = entities.loc[(entities["entity_type"] == k) & entities["ts"].notna()]
            frames.append(pd.DataFrame({"key_type": k, "key": sub["value"],
                                        "did": sub["did"], "ts": sub["ts"]}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["key_type", "key", "did", "ts"])


def coactivity_edges(posts: pd.DataFrame, entities: pd.DataFrame, cfg: Config,
                     window_s: int) -> tuple[pd.DataFrame, dict]:
    """Undirected account pairs that acted on the same key within `window_s`
    seconds of each other. A sliding window is used rather than fixed buckets,
    so two posts 10 s apart are never split by a bucket boundary.

    Windows holding more than `max_accounts_per_window` accounts (viral links,
    trending posts) are skipped and counted, since pairing everyone there adds
    many edges and little signal.

    Output is an edge list; the graph and community detection are built on top
    of it in the algorithm stage."""
    ke = _keyed_events(posts, entities, cfg.coactivity_keys)
    n_keyed = len(ke)
    # Only keys used by 2+ accounts can produce pairs; drop the rest up front.
    n_acc = ke.groupby(["key_type", "key"])["did"].transform("nunique")
    ke = ke.loc[n_acc >= 2].sort_values(["key_type", "key", "ts"], kind="stable")
    ke["t"] = ke["ts"].map(lambda t: t.timestamp())

    pair_counts: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
    pair_keys: dict[tuple, set] = defaultdict(set)
    pair_first: dict[tuple, float] = {}
    pair_last: dict[tuple, float] = {}
    skipped_windows = 0
    groups_used = 0

    for (ktype, key), g in ke.groupby(["key_type", "key"], sort=False):
        if g["did"].nunique() < 2:
            continue
        groups_used += 1
        dids = g["did"].to_numpy()
        ts = g["t"].to_numpy()
        n = len(ts)
        j = 0
        for i in range(n):
            if j < i + 1:
                j = i + 1
            while j < n and ts[j] - ts[i] <= window_s:
                j += 1
            window_dids = set(dids[i:j])
            if len(window_dids) > cfg.max_accounts_per_window:
                skipped_windows += 1
                continue
            a = dids[i]
            for b in set(dids[i + 1:j]):
                if b == a:
                    continue
                pair = (a, b) if a < b else (b, a)
                pair_counts[pair][ktype] += 1
                pair_keys[pair].add((ktype, key))
                pair_first[pair] = min(pair_first.get(pair, ts[i]), ts[i])
                pair_last[pair] = max(pair_last.get(pair, ts[i]), ts[i])

    rows = []
    for pair, counts in pair_counts.items():
        row = {"did_a": pair[0], "did_b": pair[1], "window_s": window_s}
        for k in cfg.coactivity_keys:
            row[f"n_{k}"] = counts.get(k, 0)
        row["n_cooccurrences"] = sum(counts.values())
        row["n_distinct_keys"] = len(pair_keys[pair])
        row["first_ts"] = pd.Timestamp(pair_first[pair], unit="s", tz="UTC")
        row["last_ts"] = pd.Timestamp(pair_last[pair], unit="s", tz="UTC")
        rows.append(row)
    cols = (["did_a", "did_b", "window_s"] + [f"n_{k}" for k in cfg.coactivity_keys]
            + ["n_cooccurrences", "n_distinct_keys", "first_ts", "last_ts"])
    edges = pd.DataFrame(rows, columns=cols)
    if not edges.empty:
        edges = edges.sort_values("n_distinct_keys", ascending=False).reset_index(drop=True)
    stats = {"window_s": window_s, "keyed_events": int(n_keyed),
             "key_groups_with_2plus_accounts": groups_used,
             "dense_windows_skipped": skipped_windows, "edges": int(len(edges))}
    return edges, stats
