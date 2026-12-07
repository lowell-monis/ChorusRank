"""Run the full preprocessing pipeline.

    python -m chorusrank_preprocess.pipeline --out data/processed
    python -m chorusrank_preprocess.pipeline --write-mongo        # also pp_* collections
    python -m chorusrank_preprocess.pipeline --jsonl-dir fixtures # offline source
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import entities as E
from . import integrate as I
from . import labels as L
from . import posts as P
from . import temporal as T
from .config import Config
from .load import load_all
from .report import write_report

# Raw nested columns that are replaced by extracted fields in the outputs.
DROP_FROM_POSTS = ["embed", "raw_payload__indexedAt", "raw_payload__record__via",
                   "raw_payload__record__bridgyOriginalUrl", "raw_payload__record__tags"]


def _jsonable(v):
    if isinstance(v, dict):
        return True
    if isinstance(v, (list, tuple)) and any(isinstance(x, (dict, list)) for x in v):
        return True
    return False


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Nested dict columns (facets, labels) are stored as JSON strings; lists of
    strings stay native lists."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna()
            if sample.map(_jsonable).any():
                df[c] = df[c].map(lambda v: json.dumps(v, default=str)
                                  if isinstance(v, (dict, list, tuple)) else v)
            elif sample.map(lambda v: isinstance(v, (list, tuple))).any():
                df[c] = df[c].map(lambda v: [str(x) for x in v]
                                  if isinstance(v, (list, tuple)) else None)
    return df


def _write_mongo(cfg: Config, tables: dict[str, pd.DataFrame]) -> None:
    import os

    from pymongo import MongoClient

    client = MongoClient(cfg.mongo_uri or os.environ["MONGO_URI"])
    db = client[cfg.mongo_db]
    for name, df in tables.items():
        coll = db[cfg.mongo_out_prefix + name]
        coll.drop()
        clean = _parquet_safe(df).astype(object).where(df.notna(), None)
        recs = []
        for r in clean.to_dict("records"):
            recs.append({k: (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v)
                         for k, v in r.items()})
        for i in range(0, len(recs), 5000):
            coll.insert_many(recs[i:i + 5000], ordered=False)
        print(f"  mongo: {coll.full_name} ({len(recs):,} docs)")
    client.close()


def run(cfg: Config) -> dict:
    t0 = time.time()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {"config": {k: (sorted(v) if isinstance(v, frozenset) else v)
                              for k, v in vars(cfg).items() if k != "mongo_uri"}}

    print("1/7 loading")
    raw = load_all(cfg)

    print("2/7 posts: record dedup, timestamps, text normalization")
    posts, stats["dedup"] = P.build_posts(raw["events"], cfg)
    posts = T.add_buckets(posts, cfg)
    posts, stats["time_slices"] = T.add_time_slices(posts, cfg)
    groups = P.content_groups(posts)

    print("3/7 entities and interactions")
    hmap = I.handle_map(posts, raw["profiles"])
    entities = E.extract_post_entities(posts, hmap)
    interactions = E.build_interactions(posts, entities)

    print("4/7 activity buckets and co-activity edges")
    activity = T.activity_buckets(posts, cfg)
    edges, stats["coactivity"] = [], []
    for w in cfg.coactivity_windows_s:
        e, s = T.coactivity_edges(posts, entities, cfg, w)
        edges.append(e)
        stats["coactivity"].append(s)
    coact = pd.concat(edges, ignore_index=True)

    print("5/7 labels")
    now = pd.Timestamp.now(tz="UTC")
    timeline = L.status_timeline(raw["status"])
    raw_labels = L.collect_account_labels(raw["status"], raw["profiles"], posts)
    resolved = L.resolve_labels(raw_labels, cfg, now)
    all_dids = (pd.Index(posts["did"].unique()).union(raw["profiles"]["did"].dropna().unique())
                .union(timeline["did"].unique()))
    labels = L.fuse_labels(all_dids, L.status_summary(timeline),
                           L.label_summary(resolved, cfg), raw["profiles"], cfg)

    print("6/7 integrating accounts")
    accounts = I.build_accounts(posts, entities, interactions, groups, raw["profiles"], labels)

    posts_out = posts.drop(columns=[c for c in DROP_FROM_POSTS if c in posts])
    posts_out = posts_out.assign(
        embed_type=posts["embed"].map(lambda e: e.get("$type") if isinstance(e, dict) else None))
    tables = {
        "posts": posts_out, "content_groups": groups, "post_entities": entities,
        "interactions": interactions, "activity_buckets": activity,
        "coactivity_edges": coact, "status_timeline": timeline,
        "account_labels_raw": resolved, "labels": labels, "accounts": accounts,
    }

    print("7/7 writing outputs")
    for name, df in tables.items():
        _parquet_safe(df).to_parquet(out / f"{name}.parquet", index=False)
        print(f"  {name}.parquet  {len(df):,} rows")
    if cfg.write_mongo:
        _write_mongo(cfg, tables)

    write_report(out, tables, stats)
    print(f"done in {time.time() - t0:.1f}s -> {out}/")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mongo-uri", help="defaults to $MONGO_URI")
    ap.add_argument("--db", default="ChorusRank")
    ap.add_argument("--jsonl-dir", help="read <collection>.jsonl files instead of MongoDB")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--write-mongo", action="store_true",
                    help="also write results to pp_* collections")
    ap.add_argument("--bucket-widths", default="60,300,900", help="seconds, comma-separated")
    ap.add_argument("--coactivity-windows", default="60,300,900", help="seconds, comma-separated")
    ap.add_argument("--max-accounts-per-window", type=int, default=50)
    ap.add_argument("--min-checks", type=int, default=3,
                    help="valid re-checks needed before an account can be a negative")
    ap.add_argument("--min-check-span-days", type=float, default=2.0)
    ap.add_argument("--min-tokens", type=int, default=4)
    ap.add_argument("--keep-numbers", action="store_true", help="don't mask digit runs")
    ap.add_argument("--time-slices", type=int, default=3)
    a = ap.parse_args(argv)
    ints = lambda s: tuple(int(x) for x in s.split(",") if x)  # noqa: E731
    cfg = Config(
        mongo_uri=a.mongo_uri, mongo_db=a.db, jsonl_dir=a.jsonl_dir, out_dir=a.out,
        write_mongo=a.write_mongo, bucket_widths_s=ints(a.bucket_widths),
        coactivity_windows_s=ints(a.coactivity_windows),
        max_accounts_per_window=a.max_accounts_per_window,
        min_valid_checks_for_negative=a.min_checks,
        min_check_span_days_for_negative=a.min_check_span_days,
        min_tokens_for_hash=a.min_tokens, mask_numbers=not a.keep_numbers,
        n_time_slices=a.time_slices,
    )
    run(cfg)


if __name__ == "__main__":
    main()
