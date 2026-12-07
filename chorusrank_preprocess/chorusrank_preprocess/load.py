"""Read the three source collections (or JSONL copies of them) into DataFrames.

Only the fields the pipeline uses are pulled from MongoDB. `raw_payload` is
large and mostly duplicates top-level fields, so only a few paths from it are
projected.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from .config import Config

EVENT_FIELDS = [
    "event_id", "did", "handle", "collection", "created_at", "collected_at",
    "last_checked_at", "post_uri", "cid", "rkey", "text", "previous_text",
    "is_deleted", "is_edited", "facets", "mentions", "urls", "domains", "tags",
    "langs", "reply_parent_did", "reply_parent_uri", "reply_root_did",
    "reply_root_uri", "quote_did", "quote_uri", "reposted_did", "reposted_uri",
    "like_count", "repost_count", "reply_count", "quote_count", "query_tag",
    "matched_queries", "stratum", "author_labels", "post_labels", "embed",
    "raw_payload.indexedAt", "raw_payload.record.via",
    "raw_payload.record.bridgyOriginalUrl", "raw_payload.record.tags",
]

PROFILE_FIELDS = [
    "did", "handle", "display_name", "description", "created_at", "enriched_at",
    "followers_count", "follows_count", "posts_count", "has_avatar", "has_banner",
    "is_self_declared_bot", "is_self_labeled", "has_moderation_labels",
    "label_flag_bot", "label_flag_hide", "label_flag_spam", "label_flag_suspend",
    "label_flag_takedown", "label_flag_warn", "label_values", "label_sources",
    "raw_labels", "raw_profile.website", "raw_profile.joinedViaStarterPack.uri",
]

STATUS_FIELDS = [
    "did", "handle", "status", "status_code", "error_name", "error_message",
    "raw_labels", "label_values", "label_strict_takedown",
    "label_broad_inauthentic", "label_churn", "is_self_declared_bot",
    "is_bot_labeled", "label_category", "checked_at", "check_date",
]


def _get_path(doc: dict, path: str):
    cur = doc
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _flatten(doc: dict, fields: list[str]) -> dict:
    """Keep requested fields; nested paths become underscore-joined columns."""
    return {f.replace(".", "__"): _get_path(doc, f) for f in fields}


def _from_mongo(cfg: Config, coll_name: str, fields: list[str]) -> pd.DataFrame:
    from pymongo import MongoClient

    uri = cfg.mongo_uri or os.environ.get("MONGO_URI")
    if not uri:
        raise SystemExit("Set MONGO_URI or pass --mongo-uri")
    client = MongoClient(uri)
    coll = client[cfg.mongo_db][coll_name]
    projection = {f: 1 for f in fields}
    projection["_id"] = 0
    rows = [_flatten(d, fields) for d in coll.find({}, projection, batch_size=2000)]
    client.close()
    return pd.DataFrame(rows, columns=[f.replace(".", "__") for f in fields])


def _from_jsonl(path: Path, fields: list[str]) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(_flatten(json.loads(line), fields))
    return pd.DataFrame(rows, columns=[f.replace(".", "__") for f in fields])


def load_all(cfg: Config) -> dict[str, pd.DataFrame]:
    specs = {
        "events": (cfg.events_coll, EVENT_FIELDS),
        "profiles": (cfg.profiles_coll, PROFILE_FIELDS),
        "status": (cfg.status_coll, STATUS_FIELDS),
    }
    out = {}
    for key, (coll, fields) in specs.items():
        if cfg.jsonl_dir:
            out[key] = _from_jsonl(Path(cfg.jsonl_dir) / f"{coll}.jsonl", fields)
        else:
            out[key] = _from_mongo(cfg, coll, fields)
        print(f"  loaded {key}: {len(out[key]):,} rows")
    return out
