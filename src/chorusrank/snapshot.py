"""
Freeze the Atlas collections into a dated Parquet snapshot and load it back.

Every analysis reads the snapshot, never the live database, so numbers in the slides and report agree.
Nested fields are stored as JSON strings and listed in manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import certifi
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

COLLECTIONS = ["events", "profiles", "status_history"]
ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = ROOT / "data" / "snapshot"


def _connect():
    """
    Read-only handle to the Atlas database named in .env.

    :returns: pymongo Database, the ChorusRank database
    """
    load_dotenv(ROOT / ".env")
    uri = os.getenv("MONGO_URI")
    if not uri:
        raise RuntimeError("MONGO_URI is not set")
    client = MongoClient(uri, tls=True, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=20000)
    return client[os.getenv("MONGO_DB_NAME") or "ChorusRank"]


def _is_nested(v):
    """
    Whether a value needs JSON encoding to fit a Parquet column.

    :param v: any, field value
    :returns: bool, True for dicts and lists holding dicts or lists
    """
    return isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v))


def _flatten(docs):
    """
    Turn Mongo documents into a DataFrame, encoding nested fields as JSON strings.

    :param docs: list of dict, Mongo documents, changed in place
    :returns: (DataFrame, list of str), table and the names of JSON encoded columns
    """
    json_cols = set()
    for d in docs:
        d["_id"] = str(d["_id"])
        for k, v in d.items():
            if _is_nested(v):
                json_cols.add(k)
    for d in docs:
        for k in json_cols:
            if k in d and d[k] is not None:
                d[k] = json.dumps(d[k], default=str, ensure_ascii=False)
    return pd.DataFrame(docs), sorted(json_cols)


def _git_sha():
    """
    Current commit of the repository.

    :returns: str or None, commit hash, None outside git
    """
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def export(date: str | None = None, out_dir: Path = SNAPSHOT_DIR) -> Path:
    """
    Copy all collections to Parquet with a manifest of row counts, commit, and probe dates.
    Refuses to overwrite an existing snapshot.

    :param date: str or None, snapshot folder name, today in UTC when None
    :param out_dir: Path, parent folder of all snapshots
    :returns: Path, the new snapshot folder
    """
    db = _connect()
    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    target = out_dir / date
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"snapshot {target} already exists")
    target.mkdir(parents=True, exist_ok=True)

    manifest = {
        "snapshot_date": date,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "db_name": db.name,
        "collections": {},
    }
    for name in COLLECTIONS:
        docs = list(db[name].find({}))
        df, json_cols = _flatten(docs)
        df.to_parquet(target / f"{name}.parquet", index=False)
        info = {"rows": len(df), "json_columns": json_cols}
        if "last_checked_at" in df:
            checked = df["last_checked_at"].dropna().astype(str)
            info["max_last_checked_at"] = checked.max() if len(checked) else None
            info["last_checked_by_day"] = dict(sorted(Counter(checked.str[:10]).items())[-5:])
        manifest["collections"][name] = info
        print(f"{name} {len(df)} rows")

    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"snapshot written to {target}")
    return target


def latest_snapshot(out_dir: Path = SNAPSHOT_DIR) -> Path:
    """
    Most recent snapshot folder.

    :param out_dir: Path, parent folder of all snapshots
    :returns: Path, latest folder that has a manifest
    """
    dirs = sorted(p for p in out_dir.glob("*") if (p / "manifest.json").exists())
    if not dirs:
        raise FileNotFoundError(f"no snapshot found in {out_dir}, run python -m chorusrank.snapshot export")
    return dirs[-1]


def load(name: str, date: str | None = None, parse_json: bool = True, out_dir: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    """
    Load one collection from a snapshot. Fails if the file is missing or its row count differs from the manifest.

    :param name: str, events, profiles, or status_history
    :param date: str or None, snapshot folder name, latest when None
    :param parse_json: bool, decode JSON encoded columns back to Python objects
    :param out_dir: Path, parent folder of all snapshots
    :returns: DataFrame, the collection
    """
    target = out_dir / date if date else latest_snapshot(out_dir)
    manifest = json.loads((target / "manifest.json").read_text())
    info = manifest["collections"][name]
    df = pd.read_parquet(target / f"{name}.parquet")
    if len(df) != info["rows"]:
        raise ValueError(f"{name} has {len(df)} rows but the manifest says {info['rows']}")
    if parse_json:
        for col in info["json_columns"]:
            df[col] = df[col].map(lambda s: json.loads(s) if isinstance(s, str) else s)
    return df


def main():
    """
    Command line entry, export a new snapshot or print the latest manifest.
    """
    parser = argparse.ArgumentParser(description="ChorusRank snapshot tool")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--date", default=None)
    sub.add_parser("info")
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.date)
    else:
        print((latest_snapshot() / "manifest.json").read_text())


if __name__ == "__main__":
    main()
