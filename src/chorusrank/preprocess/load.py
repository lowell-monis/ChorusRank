"""
Read the three source collections into DataFrames, from the frozen snapshot by default.

Only the fields the pipeline uses are kept. Nested paths such as raw_payload.indexedAt become
columns named with double underscores, for example raw_payload__indexedAt.
"""

from __future__ import annotations

import os

import pandas as pd

from .. import snapshot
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
    # one document per account: the status history is rebuilt from these
    "first_checked_at", "last_checked_at", "check_count", "initial_status",
    "initial_category", "transitions",
]

SOURCES = {"events": ("events", EVENT_FIELDS), "profiles": ("profiles", PROFILE_FIELDS),
           "status": ("status_history", STATUS_FIELDS)}


def get_path(doc: dict, path: str):
    """
    Value at a dotted path inside nested dictionaries.

    :param doc: dict, document
    :param path: str, dotted path such as raw_payload.record.via
    :returns: any, the value, None when any step is missing
    """
    cur = doc
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def column_name(path: str) -> str:
    """
    Column name for a dotted path.

    :param path: str, dotted path
    :returns: str, path with dots replaced by double underscores
    """
    return path.replace(".", "__")


def select_fields(rows, fields: list[str]) -> pd.DataFrame:
    """
    Table of the requested fields from a sequence of documents.

    :param rows: iterable of dict, documents
    :param fields: list of str, dotted field paths
    :returns: DataFrame, one column per field
    """
    return pd.DataFrame([{column_name(f): get_path(d, f) for f in fields} for d in rows],
                        columns=[column_name(f) for f in fields])


def from_snapshot(collection: str, fields: list[str], date: str | None) -> pd.DataFrame:
    """
    Read one collection from the frozen snapshot.

    :param collection: str, collection name
    :param fields: list of str, dotted field paths
    :param date: str or None, snapshot folder, the latest when None
    :returns: DataFrame, one column per field
    """
    df = snapshot.load(collection, date, parse_json=True)
    return select_fields(df.to_dict("records"), fields)


def from_mongo(cfg: Config, collection: str, fields: list[str]) -> pd.DataFrame:
    """
    Read one collection from live Atlas. Results will not match the snapshot.

    :param cfg: Config, settings with the connection details
    :param collection: str, collection name
    :param fields: list of str, dotted field paths
    :returns: DataFrame, one column per field
    """
    import certifi
    from pymongo import MongoClient

    uri = cfg.mongo_uri or os.environ.get("MONGO_URI")
    if not uri:
        raise SystemExit("set MONGO_URI or pass --mongo-uri")
    with MongoClient(uri, tls=True, tlsCAFile=certifi.where()) as client:
        projection = {f: 1 for f in fields} | {"_id": 0}
        return select_fields(client[cfg.mongo_db][collection].find({}, projection, batch_size=2000), fields)


def load_all(cfg: Config) -> dict[str, pd.DataFrame]:
    """
    Read events, profiles, and status history.

    :param cfg: Config, settings
    :returns: dict of str to DataFrame, keyed events, profiles, status
    """
    out = {}
    for key, (collection, fields) in SOURCES.items():
        out[key] = (from_mongo(cfg, collection, fields) if cfg.from_mongo
                    else from_snapshot(collection, fields, cfg.snapshot))
        print(f"  loaded {key} {len(out[key]):,} rows")
    return out
