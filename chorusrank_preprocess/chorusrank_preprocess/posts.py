"""Turn raw events into a clean posts table: record-level dedup, timestamps,
normalized text, duplicate-content keys, and deleted/edited handling."""
from __future__ import annotations

import pandas as pd

from .config import Config
from .text import content_hash, display_clean, normalize


def _to_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")


def dedupe_records(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The same record can be collected several times (several search queries,
    re-collection runs). Keep one row per event_id: the most recently checked
    copy, with the union of the queries that matched it.

    This is *record* dedup only. Identical text posted by *different* accounts
    is kept, because those copies are the coordination signal."""
    ev = ev.copy()
    missing = ev["event_id"].isna()
    ev.loc[missing, "event_id"] = ev.loc[missing, "did"] + "_" + ev.loc[missing, "rkey"].astype(str)
    ev["_order"] = _to_utc(ev["last_checked_at"]).fillna(_to_utc(ev["collected_at"]))

    def _union(series):
        vals = set()
        for x in series:
            if isinstance(x, str):
                vals.add(x)
            elif x is not None:
                try:
                    vals.update(v for v in x if isinstance(v, str))
                except TypeError:
                    pass
        return sorted(vals)

    queries = (ev.assign(_q=ev["matched_queries"])
                 .groupby("event_id")
                 .agg(_qs=("_q", _union), _tags=("query_tag", _union),
                      n_collected_copies=("event_id", "size")))
    # A record seen as deleted in any copy is deleted.
    deleted_any = ev.groupby("event_id")["is_deleted"].agg(lambda s: bool(s.fillna(False).any()))
    ev = (ev.sort_values("_order", na_position="first", kind="stable")
            .drop_duplicates("event_id", keep="last")
            .drop(columns="_order")
            .set_index("event_id"))
    ev["matched_queries"] = queries["_qs"]
    ev["query_tags"] = queries["_tags"]
    ev["n_collected_copies"] = queries["n_collected_copies"]
    ev["is_deleted"] = deleted_any
    stats = {"raw_event_rows": int(len(missing)),
             "unique_event_ids": int(len(ev)),
             "duplicate_rows_removed": int(len(missing) - len(ev))}
    return ev.reset_index(), stats


def add_timestamps(ev: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """`created_at` is set by the client and can be wrong or deliberately
    backdated (archive importers). `indexedAt` is when Bluesky's AppView saw
    the record. Use created_at unless it disagrees with indexedAt beyond the
    configured limits, in which case use indexedAt and flag the row."""
    ev = ev.copy()
    ev["created_ts"] = _to_utc(ev["created_at"])
    ev["indexed_ts"] = _to_utc(ev["raw_payload__indexedAt"])
    ev["collected_ts"] = _to_utc(ev["collected_at"])
    skew = (ev["created_ts"] - ev["indexed_ts"]).dt.total_seconds()
    ev["is_future_dated"] = skew > cfg.max_future_skew_s
    ev["is_backdated"] = skew < -cfg.max_backdate_s
    use_indexed = ev["is_future_dated"] | ev["is_backdated"] | ev["created_ts"].isna()
    ev["ts"] = ev["created_ts"].where(~use_indexed, ev["indexed_ts"])
    ev["ts_source"] = "created_at"
    ev.loc[use_indexed & ev["indexed_ts"].notna(), "ts_source"] = "indexedAt"
    ev.loc[ev["ts"].isna(), "ts_source"] = "missing"
    ev["clock_skew_s"] = skew
    return ev


def add_text_features(ev: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ev = ev.copy()
    normed = [
        normalize(t if isinstance(t, str) else None, f,
                  mask_numbers=cfg.mask_numbers, drop_emoji=cfg.drop_emoji_in_norm)
        for t, f in zip(ev["text"], ev["facets"])
    ]
    nt = pd.DataFrame(normed, index=ev.index)
    ev = ev.join(nt)
    ev["display_text"] = ev["text"].map(display_clean)
    ev["content_hash"] = [
        content_hash(t, n, cfg.min_tokens_for_hash)
        for t, n in zip(ev["norm_text"], ev["n_content_tokens"])
    ]
    # Edited posts: hash the earlier version too, so an account that edits a
    # copied post afterwards can still be matched on what it first posted.
    prev = [
        normalize(t, None, mask_numbers=cfg.mask_numbers, drop_emoji=cfg.drop_emoji_in_norm)
        if isinstance(t, str) else None
        for t in ev["previous_text"]
    ]
    ev["prev_content_hash"] = [
        content_hash(p["norm_text"], p["n_content_tokens"], cfg.min_tokens_for_hash) if p else None
        for p in prev
    ]
    return ev


def add_flags(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    ev["is_deleted"] = ev["is_deleted"].fillna(False).astype(bool)
    ev["is_edited"] = ev["is_edited"].fillna(False).astype(bool)
    ev["is_repost"] = ev["collection"].eq("app.bsky.feed.repost")
    ev["is_post"] = ev["collection"].eq("app.bsky.feed.post")
    ev["is_reply"] = ev["reply_parent_uri"].notna()
    ev["is_quote"] = ev["quote_uri"].notna()
    ev["has_text"] = ev["text"].map(lambda t: isinstance(t, str) and t.strip() != "")
    # Posts bridged from the fediverse are automated by design, not inauthentic.
    via = ev["raw_payload__record__via"].fillna("").astype(str).str.lower()
    ev["is_bridged"] = ev["raw_payload__record__bridgyOriginalUrl"].notna() | via.str.contains("bridgy")
    ev["client_via"] = ev["raw_payload__record__via"]
    # Deleted posts stay in the data: the activity happened, and deleting after a
    # burst is itself a pattern. Text-based steps use them only if the text was
    # captured before deletion.
    ev["text_status"] = "available"
    ev.loc[~ev["has_text"] & ev["is_deleted"], "text_status"] = "deleted_no_text"
    ev.loc[~ev["has_text"] & ~ev["is_deleted"], "text_status"] = "no_text"
    ev.loc[ev["has_text"] & ev["is_deleted"], "text_status"] = "deleted_text_captured"
    ev["similarity_eligible"] = ev["is_post"] & ev["content_hash"].notna()
    return ev


def content_groups(posts: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicate groups after normalization (one row per content_hash).
    Near-duplicates are left to the MinHash/LSH stage."""
    p = posts.loc[posts["similarity_eligible"]]
    g = p.groupby("content_hash").agg(
        n_posts=("event_id", "size"),
        n_accounts=("did", "nunique"),
        first_ts=("ts", "min"),
        last_ts=("ts", "max"),
        n_deleted=("is_deleted", "sum"),
        example_text=("display_text", "first"),
    )
    g["span_s"] = (g["last_ts"] - g["first_ts"]).dt.total_seconds()
    g["cross_account"] = g["n_accounts"] > 1
    return g.sort_values(["n_accounts", "n_posts"], ascending=False).reset_index()


def build_posts(events: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    ev, stats = dedupe_records(events)
    ev = add_timestamps(ev, cfg)
    ev = add_text_features(ev, cfg)
    ev = add_flags(ev)
    return ev, stats
