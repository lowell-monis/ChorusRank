"""
Run the full preprocessing pipeline on the frozen snapshot.

uv run python -m chorusrank.preprocess
uv run python -m chorusrank.preprocess --snapshot 2026-12-06 --out data/processed/clean/2026-12-06
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .. import snapshot
from .config import Config
from .entities import build_interactions, extract_post_entities
from .integrate import build_accounts, handle_map
from .labels import collect_account_labels, fuse_labels, label_summary, resolve_labels, status_summary, status_timeline
from .load import load_all
from .posts import build_posts, content_groups, load_repost_times
from .report import write_report
from .temporal import activity_buckets, add_buckets, add_time_slices

ROOT = Path(__file__).resolve().parents[3]
DROP_FROM_POSTS = ["embed", "raw_payload__indexedAt", "raw_payload__record__via",
                   "raw_payload__record__bridgyOriginalUrl", "raw_payload__record__tags"]


def needs_json(v) -> bool:
    """
    Whether a cell must be stored as JSON text because Parquet cannot hold it as is.

    :param v: any, cell value
    :returns: bool, True for dicts and lists holding dicts or lists
    """
    return isinstance(v, dict) or (isinstance(v, (list, tuple)) and any(isinstance(x, (dict, list)) for x in v))


def parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Copy of a table that Parquet can store. Nested columns become JSON strings and lists of scalars
    become lists of strings.

    :param df: DataFrame, table
    :returns: DataFrame, storable copy
    """
    df = df.copy()
    for c in df.columns[df.dtypes == object]:
        sample = df[c].dropna()
        if sample.map(needs_json).any():
            df[c] = df[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (dict, list, tuple)) else v)
        elif sample.map(lambda v: isinstance(v, (list, tuple))).any():
            df[c] = df[c].map(lambda v: [str(x) for x in v] if isinstance(v, (list, tuple)) else None)
    return df


def write_mongo(cfg: Config, tables: dict[str, pd.DataFrame]) -> None:
    """
    Replace the pp_ collections in Atlas with the output tables. The source collections are not touched.

    :param cfg: Config, connection settings and collection prefix
    :param tables: dict of str to DataFrame, output tables
    """
    import os

    import certifi
    from pymongo import MongoClient

    with MongoClient(cfg.mongo_uri or os.environ["MONGO_URI"], tls=True, tlsCAFile=certifi.where()) as client:
        db = client[cfg.mongo_db]
        for name, df in tables.items():
            coll = db[cfg.mongo_out_prefix + name]
            coll.drop()
            clean = parquet_safe(df).astype(object).where(df.notna(), None)
            recs = [{k: v.to_pydatetime() if isinstance(v, pd.Timestamp) else v for k, v in r.items()}
                    for r in clean.to_dict("records")]
            for i in range(0, len(recs), 5000):
                coll.insert_many(recs[i:i + 5000], ordered=False)
            print(f"  mongo {coll.full_name} {len(recs):,} docs")


def run(cfg: Config) -> dict:
    """
    Build every output table, write them as Parquet, and write the report.

    :param cfg: Config, settings
    :returns: dict, statistics of the run
    """
    t0 = time.time()
    snap = cfg.snapshot or snapshot.latest_snapshot().name
    cfg.snapshot = snap
    out = Path(cfg.out_dir) if cfg.out_dir else ROOT / "data" / "processed" / "clean" / snap
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((snapshot.SNAPSHOT_DIR / snap / "manifest.json").read_text())
    reference_time = pd.Timestamp(manifest.get("reference_time") or manifest["exported_at"])
    stats: dict = {"snapshot": snap, "config": {k: sorted(v) if isinstance(v, frozenset) else v
                                                for k, v in vars(cfg).items() if k != "mongo_uri"}}

    print("loading")
    raw = load_all(cfg)

    print("posts")
    repost_times = load_repost_times(cfg.repost_times, ROOT / "data" / "processed" / "reposts" / snap)
    posts, stats["dedup"] = build_posts(raw["events"], cfg, repost_times)
    stats["dedup"]["repost_times_recovered"] = int(posts["ts_source"].eq("repost_backfill").sum())
    posts = add_buckets(posts, cfg)
    posts, stats["time_slices"] = add_time_slices(posts, cfg)
    groups = content_groups(posts)

    print("entities and interactions")
    handles = handle_map(posts, raw["profiles"])
    entities = extract_post_entities(posts, handles)
    interactions = build_interactions(posts, entities)
    activity = activity_buckets(posts, cfg)

    print("labels")
    timeline = status_timeline(raw["status"])
    resolved = resolve_labels(collect_account_labels(raw["status"], raw["profiles"], posts), cfg, reference_time)
    all_dids = pd.Index(posts["did"].unique()).union(raw["profiles"]["did"].dropna().unique()).union(timeline["did"].unique())
    labels = fuse_labels(all_dids, status_summary(timeline), label_summary(resolved, cfg), raw["profiles"], cfg)

    print("accounts")
    accounts = build_accounts(posts, entities, interactions, groups, raw["profiles"], labels)

    posts_out = posts.drop(columns=[c for c in DROP_FROM_POSTS if c in posts]).assign(
        embed_type=posts["embed"].map(lambda e: e.get("$type") if isinstance(e, dict) else None))
    tables = {"posts": posts_out, "content_groups": groups, "post_entities": entities, "interactions": interactions,
              "activity_buckets": activity, "status_timeline": timeline, "account_labels_raw": resolved,
              "labels": labels, "accounts": accounts}

    print("writing")
    for name, df in tables.items():
        parquet_safe(df).to_parquet(out / f"{name}.parquet", index=False)
        print(f"  {name}.parquet {len(df):,} rows")
    if cfg.write_mongo:
        write_mongo(cfg, tables)
    write_report(out, tables, stats)
    print(f"done in {time.time() - t0:.1f}s, written to {out}")
    return stats


def parse_args(argv=None) -> Config:
    """
    Settings from the command line.

    :param argv: list of str or None, arguments, sys.argv when None
    :returns: Config, settings
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", help="snapshot folder, latest when omitted")
    ap.add_argument("--from-mongo", action="store_true", help="read live Atlas instead of the snapshot")
    ap.add_argument("--mongo-uri", help="MONGO_URI when omitted")
    ap.add_argument("--db", default="ChorusRank")
    ap.add_argument("--out", help="output folder, data/processed/clean/<snapshot> when omitted")
    ap.add_argument("--write-mongo", action="store_true", help="also replace the pp_ collections in Atlas")
    ap.add_argument("--repost-times", help="repost backfill parquet, found automatically when omitted")
    ap.add_argument("--bucket-widths", default="60,300,900", help="seconds, comma separated")
    ap.add_argument("--min-checks", type=int, default=3, help="valid checks needed before an account can be negative")
    ap.add_argument("--min-check-span-days", type=float, default=2.0)
    ap.add_argument("--min-tokens", type=int, default=4)
    ap.add_argument("--keep-numbers", action="store_true", help="do not mask digit runs")
    ap.add_argument("--time-slices", type=int, default=3)
    a = ap.parse_args(argv)
    return Config(
        snapshot=a.snapshot, from_mongo=a.from_mongo, mongo_uri=a.mongo_uri, mongo_db=a.db, out_dir=a.out,
        write_mongo=a.write_mongo, repost_times=a.repost_times,
        bucket_widths_s=tuple(int(x) for x in a.bucket_widths.split(",") if x),
        min_valid_checks_for_negative=a.min_checks, min_check_span_days_for_negative=a.min_check_span_days,
        min_tokens_for_hash=a.min_tokens, mask_numbers=not a.keep_numbers, n_time_slices=a.time_slices,
    )


def main(argv=None):
    """
    Command line entry.

    :param argv: list of str or None, arguments, sys.argv when None
    """
    run(parse_args(argv))


if __name__ == "__main__":
    main()
