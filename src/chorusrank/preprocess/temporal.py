"""
Time intervals, meaning fixed activity buckets per account and equal-count time slices for evaluation.
Co-activity between accounts is built in chorusrank.graph.coactivity.
"""

from __future__ import annotations

import pandas as pd

from .config import Config

BUCKET_COUNTS = {"n_events": ("event_id", "size"), "n_posts": ("is_post", "sum"), "n_reposts": ("is_repost", "sum"),
                 "n_replies": ("is_reply", "sum"), "n_quotes": ("is_quote", "sum"), "n_deleted": ("is_deleted", "sum"),
                 "n_distinct_content": ("content_hash", "nunique")}


def add_buckets(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Floor each record's time to the start of its bucket, one column per bucket width.

    :param posts: DataFrame, posts table with ts
    :param cfg: Config, bucket widths
    :returns: DataFrame, posts with bucket_<width>s columns
    """
    return posts.assign(**{f"bucket_{w}s": posts["ts"].dt.floor(f"{w}s") for w in cfg.bucket_widths_s})


def add_time_slices(posts: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """
    Split posts into n slices T1 to Tn holding equal numbers of records, for per-slice evaluation.

    :param posts: DataFrame, posts table with ts
    :param cfg: Config, number of slices
    :returns: (DataFrame, list of dict), posts with time_slice, and each slice's start and end
    """
    posts = posts.copy()
    valid = posts["ts"].dropna().sort_values()
    if valid.empty:
        posts["time_slice"] = None
        return posts, []
    n = cfg.n_time_slices
    edges = [valid.iloc[min(len(valid) * i // n, len(valid) - 1)] for i in range(n)]
    edges.append(valid.iloc[-1] + pd.Timedelta(microseconds=1))
    labels = [f"T{i + 1}" for i in range(n)]
    posts["time_slice"] = pd.cut(posts["ts"], bins=edges, labels=labels, right=False).astype(object)
    return posts, [{"slice": labels[i], "start": str(edges[i]), "end": str(edges[i + 1])} for i in range(n)]


def activity_buckets(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Per account and bucket counts in long format, one block per bucket width.

    :param posts: DataFrame, posts table with bucket columns
    :param cfg: Config, bucket widths
    :returns: DataFrame, did, width_s, bucket_start, and the counts in BUCKET_COUNTS
    """
    p = posts.loc[posts["ts"].notna()]
    frames = []
    for w in cfg.bucket_widths_s:
        g = p.groupby(["did", f"bucket_{w}s"]).agg(**BUCKET_COUNTS).reset_index()
        frames.append(g.rename(columns={f"bucket_{w}s": "bucket_start"}).assign(width_s=w))
    return pd.concat(frames, ignore_index=True)
