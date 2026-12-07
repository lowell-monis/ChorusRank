"""
Turn raw events into a clean posts table with one row per record, corrected timestamps, normalized
text, exact-duplicate keys, and flags for deleted, edited, and bridged posts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config
from .text import content_hash, display_clean, normalize
from .util import as_list, flag, to_utc


def union_strings(series) -> list[str]:
    """
    Sorted distinct strings found in a column of strings or lists of strings.

    :param series: iterable, cells holding a string, a list, or None
    :returns: list of str, distinct values
    """
    vals = set()
    for x in series:
        vals.update(v for v in as_list(x) if isinstance(v, str))
    return sorted(vals)


def dedupe_records(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Keep one row per event_id, the most recently checked copy, with the union of the queries that matched it.
    This removes repeated collection of the same record only. Identical text from different accounts is kept,
    because those copies are the coordination signal.

    :param ev: DataFrame, raw events
    :returns: (DataFrame, dict), deduplicated events and row counts
    """
    ev = ev.copy()
    missing = ev["event_id"].isna()
    ev.loc[missing, "event_id"] = ev.loc[missing, "did"] + "_" + ev.loc[missing, "rkey"].astype(str)
    ev["_order"] = to_utc(ev["last_checked_at"]).fillna(to_utc(ev["collected_at"]))
    g = ev.groupby("event_id")
    agg = g.agg(_qs=("matched_queries", union_strings), _tags=("query_tag", union_strings),
                n_collected_copies=("event_id", "size"))
    deleted_any = g["is_deleted"].agg(lambda s: bool(s.fillna(False).any()))
    ev = (ev.sort_values("_order", na_position="first", kind="stable")
            .drop_duplicates("event_id", keep="last").drop(columns="_order").set_index("event_id"))
    ev["matched_queries"] = agg["_qs"]
    ev["query_tags"] = agg["_tags"]
    ev["n_collected_copies"] = agg["n_collected_copies"]
    ev["is_deleted"] = deleted_any
    stats = {"raw_event_rows": len(missing), "unique_event_ids": len(ev), "duplicate_rows_removed": len(missing) - len(ev)}
    return ev.reset_index(), stats


def load_repost_times(path: str | None, snapshot_dir: Path) -> pd.Series:
    """
    True repost times recovered by scripts/backfill_repost_times.py.

    :param path: str or None, parquet path, searched next to the snapshot outputs when None
    :param snapshot_dir: Path, data/processed/reposts/<snapshot> folder searched when path is None
    :returns: Series, UTC times indexed by event_id, empty when no file exists
    """
    p = Path(path) if path else snapshot_dir / "repost_times.parquet"
    if not p.exists():
        return pd.Series(dtype="datetime64[ns, UTC]")
    r = pd.read_parquet(p)
    return to_utc(r.set_index("event_id")["repost_created_at"]).dropna()


def add_timestamps(ev: pd.DataFrame, cfg: Config, repost_times: pd.Series) -> pd.DataFrame:
    """
    Pick each record's time. created_at is set by the client and can be faked, indexedAt is when Bluesky saw
    the post. created_at is used unless it is too far ahead of or behind indexedAt, then indexedAt is used.
    Reposts are different because the collector stored the reposter's profile time, not the repost time.
    Their time comes from the repost backfill when available and is left missing otherwise.

    :param ev: DataFrame, deduplicated events
    :param cfg: Config, skew limits
    :param repost_times: Series, recovered repost times indexed by event_id
    :returns: DataFrame, events with ts, ts_source, is_future_dated, is_backdated, clock_skew_s
    """
    ev = ev.copy()
    ev["created_ts"] = to_utc(ev["created_at"])
    ev["indexed_ts"] = to_utc(ev["raw_payload__indexedAt"])
    ev["collected_ts"] = to_utc(ev["collected_at"])
    skew = (ev["created_ts"] - ev["indexed_ts"]).dt.total_seconds()
    ev["clock_skew_s"] = skew
    ev["is_future_dated"] = skew > cfg.max_future_skew_s
    ev["is_backdated"] = skew < -cfg.max_backdate_s
    use_indexed = ev["is_future_dated"] | ev["is_backdated"] | ev["created_ts"].isna()
    ev["ts"] = ev["created_ts"].where(~use_indexed, ev["indexed_ts"])
    ev["ts_source"] = "created_at"
    ev.loc[use_indexed & ev["indexed_ts"].notna(), "ts_source"] = "indexedAt"

    repost = ev["collection"].eq("app.bsky.feed.repost")
    ev.loc[repost, ["is_future_dated", "is_backdated"]] = False
    ev.loc[repost, "clock_skew_s"] = float("nan")
    ev.loc[repost, "ts"] = ev.loc[repost, "event_id"].map(repost_times)
    ev.loc[repost, "ts_source"] = "repost_backfill"
    ev.loc[ev["ts"].isna(), "ts_source"] = "missing"
    return ev


def add_text_features(ev: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Normalized text, emoji, token counts, display text, and exact-duplicate keys for the current and the
    previous text. Hashing the previous text of an edited post still matches what it first copied.

    :param ev: DataFrame, events with text, facets, previous_text
    :param cfg: Config, normalization settings
    :returns: DataFrame, events with norm_text, emoji, n_tokens, n_content_tokens, facet_errors,
        display_text, content_hash, prev_content_hash
    """
    def norm(text, facets=None):
        return normalize(text if isinstance(text, str) else None, facets,
                         mask_numbers=cfg.mask_numbers, drop_emoji=cfg.drop_emoji_in_norm)

    def key(n):
        return content_hash(n["norm_text"], n["n_content_tokens"], cfg.min_tokens_for_hash)

    ev = ev.copy()
    current = [norm(t, f) for t, f in zip(ev["text"], ev["facets"])]
    ev = ev.join(pd.DataFrame(current, index=ev.index))
    ev["display_text"] = ev["text"].map(display_clean)
    ev["content_hash"] = [key(n) for n in current]
    ev["prev_content_hash"] = [key(norm(t)) if isinstance(t, str) else None for t in ev["previous_text"]]
    return ev


def add_flags(ev: pd.DataFrame) -> pd.DataFrame:
    """
    Record type flags, bridged posts, and text availability. Posts bridged from the fediverse are automated
    by design rather than inauthentic. Deleted posts stay in the data, and similarity uses them only when
    their text was captured before deletion.

    :param ev: DataFrame, events with text features
    :returns: DataFrame, events with is_post, is_repost, is_reply, is_quote, has_text, is_bridged,
        client_via, text_status, similarity_eligible
    """
    ev = ev.copy()
    ev["is_deleted"] = flag(ev, "is_deleted")
    ev["is_edited"] = flag(ev, "is_edited")
    ev["is_repost"] = ev["collection"].eq("app.bsky.feed.repost")
    ev["is_post"] = ev["collection"].eq("app.bsky.feed.post")
    ev["is_reply"] = ev["reply_parent_uri"].notna()
    ev["is_quote"] = ev["quote_uri"].notna()
    ev["has_text"] = ev["text"].map(lambda t: isinstance(t, str) and t.strip() != "")
    via = ev["raw_payload__record__via"].fillna("").astype(str).str.lower()
    ev["is_bridged"] = ev["raw_payload__record__bridgyOriginalUrl"].notna() | via.str.contains("bridgy")
    ev["client_via"] = ev["raw_payload__record__via"]
    ev["text_status"] = "available"
    ev.loc[~ev["has_text"] & ev["is_deleted"], "text_status"] = "deleted_no_text"
    ev.loc[~ev["has_text"] & ~ev["is_deleted"], "text_status"] = "no_text"
    ev.loc[ev["has_text"] & ev["is_deleted"], "text_status"] = "deleted_text_captured"
    ev["similarity_eligible"] = ev["is_post"] & ev["content_hash"].notna()
    return ev


def content_groups(posts: pd.DataFrame) -> pd.DataFrame:
    """
    Exact-duplicate groups after normalization, one row per content_hash. Near-duplicates are left to MinHash and LSH.

    :param posts: DataFrame, posts table
    :returns: DataFrame, content_hash, n_posts, n_accounts, first_ts, last_ts, n_deleted, example_text, span_s, cross_account
    """
    p = posts.loc[posts["similarity_eligible"]]
    g = p.groupby("content_hash").agg(
        n_posts=("event_id", "size"), n_accounts=("did", "nunique"), first_ts=("ts", "min"),
        last_ts=("ts", "max"), n_deleted=("is_deleted", "sum"), example_text=("display_text", "first"),
    )
    g["span_s"] = (g["last_ts"] - g["first_ts"]).dt.total_seconds()
    g["cross_account"] = g["n_accounts"] > 1
    return g.sort_values(["n_accounts", "n_posts"], ascending=False).reset_index()


def build_posts(events: pd.DataFrame, cfg: Config, repost_times: pd.Series) -> tuple[pd.DataFrame, dict]:
    """
    Full posts table from raw events.

    :param events: DataFrame, raw events
    :param cfg: Config, settings
    :param repost_times: Series, recovered repost times indexed by event_id
    :returns: (DataFrame, dict), posts table and deduplication counts
    """
    ev, stats = dedupe_records(events)
    ev = add_timestamps(ev, cfg, repost_times)
    ev = add_text_features(ev, cfg)
    return add_flags(ev), stats
