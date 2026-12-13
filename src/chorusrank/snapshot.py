"""
Freeze the Atlas collections into a dated Parquet snapshot and load it back.

Every analysis reads the snapshot, never the live database, so numbers in the slides and report agree.
Nested fields are stored as JSON strings and listed in manifest.json.

An export can be cut at an earlier time to rebuild an old snapshot from the live database. Posts collected
after the cutoff are left out, along with the profiles and status records of accounts that only appear
in them. Each status record is rewound to its state at the cutoff using its list of status changes.
Profile fields and post fields that the collector updated after the cutoff, such as follower counts or
deletion flags, cannot be rewound and keep their latest values.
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
STRICT_STATUSES = {"TAKEDOWN", "SUSPENDED_LABEL"}
BROAD_STATUSES = STRICT_STATUSES | {"SPAM_LABEL", "DEACTIVATED"}
CHURN_STATUSES = {"DEACTIVATED"}
ROOT = Path(__file__).resolve().parents[2]
# CHORUSRANK_DATA points the whole pipeline at another data folder, such as the committed sample
DATA = Path(os.environ.get("CHORUSRANK_DATA", ROOT / "data"))
SNAPSHOT_DIR = DATA / "snapshot"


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


def when(value) -> pd.Timestamp:
    """
    A stored time as a UTC timestamp.

    :param value: str or datetime or None, stored time
    :returns: Timestamp, UTC time, NaT when missing or unreadable
    """
    t = pd.to_datetime(value, utc=True, errors="coerce")
    return pd.NaT if t is None else t


def checks_as_of(doc: dict, cutoff: pd.Timestamp) -> int | None:
    """
    Number of status checks made up to the cutoff. The first check is at first_checked_at and the rest are
    taken as evenly spaced up to last_checked_at.

    :param doc: dict, status_history document before rewinding
    :param cutoff: Timestamp, UTC cutoff
    :returns: int or None, checks up to the cutoff, None when the count or times are missing
    """
    count, first, last = doc.get("check_count"), when(doc.get("first_checked_at")), when(doc.get("last_checked_at"))
    if count is None or pd.isna(count) or pd.isna(first) or pd.isna(last):
        return None
    if last <= cutoff or last <= first:
        return int(count)
    return 1 + int((int(count) - 1) * (cutoff - first) / (last - first))


def status_as_of(doc: dict, cutoff: pd.Timestamp) -> dict | None:
    """
    Rewind one status record to its state at the cutoff. Status changes after the cutoff are removed, the
    status and category become the ones the first removed change started from, and the ever flags are
    recomputed from the statuses seen up to the cutoff with the collector's own rules. The check count
    cannot be rewound exactly, so when checking went on past the cutoff it is estimated from the share of the
    checking period before the cutoff, assuming evenly spaced checks, and check_count_estimated is set.

    :param doc: dict, status_history document
    :param cutoff: Timestamp, UTC cutoff
    :returns: dict or None, rewound document, None when the account was first checked after the cutoff
    """
    if when(doc.get("first_checked_at")) > cutoff:
        return None
    changes = doc.get("transitions") or []
    kept = [t for t in changes if when(t.get("timestamp")) <= cutoff]
    later = [t for t in changes if when(t.get("timestamp")) > cutoff]
    if later:
        first_later = min(later, key=lambda t: when(t.get("timestamp")))
        labels = kept[-1].get("labels", []) if kept else []
        doc |= {"status": first_later.get("from_status"), "label_category": first_later.get("from_category"),
                "label_values": labels, "error_name": kept[-1].get("error_name") if kept else None,
                "raw_labels": [x for x in doc.get("raw_labels") or [] if isinstance(x, dict) and x.get("val") in labels],
                "status_code": None, "error_message": None, "raw_error": {},
                "last_status_change_at": kept[-1].get("timestamp") if kept else None}
    status = doc.get("status")
    seen = {doc.get("initial_status")} | {t.get("to_status") for t in kept}
    doc |= {"transitions": kept, "status_change_count": len(kept), "check_count": checks_as_of(doc, cutoff),
            "check_count_estimated": when(doc.get("last_checked_at")) > cutoff,
            "is_currently_active": status == "ACTIVE",
            "label_strict_takedown": status in STRICT_STATUSES, "label_broad_inauthentic": status in BROAD_STATUSES,
            "label_churn": status in CHURN_STATUSES, "ever_strict_takedown": bool(seen & STRICT_STATUSES),
            "ever_broad_inauthentic": bool(seen & BROAD_STATUSES), "ever_churn": bool(seen & CHURN_STATUSES)}
    if when(doc.get("last_checked_at")) > cutoff:
        doc["last_checked_at"] = cutoff.isoformat()
    return doc


def as_of(docs: dict[str, list], cutoff: pd.Timestamp) -> dict[str, list]:
    """
    Cut all collections at a time. Posts collected after it are dropped, profiles and status records are
    kept for the accounts that still have posts, and status records are rewound.

    :param docs: dict of str to list of dict, documents per collection
    :param cutoff: Timestamp, UTC cutoff
    :returns: dict of str to list of dict, cut documents per collection
    """
    events = [d for d in docs["events"] if not when(d.get("collected_at")) > cutoff]
    dids = {d.get("did") for d in events}
    profiles = [d for d in docs["profiles"] if d.get("did") in dids]
    status = [status_as_of(d, cutoff) for d in docs["status_history"] if d.get("did") in dids]
    return {"events": events, "profiles": profiles, "status_history": [d for d in status if d is not None]}


def export(date: str | None = None, out_dir: Path = SNAPSHOT_DIR, before: str | None = None) -> Path:
    """
    Copy all collections to Parquet with a manifest of row counts, commit, and probe dates.
    Refuses to overwrite an existing snapshot.

    :param date: str or None, snapshot folder name, today in UTC when None
    :param out_dir: Path, parent folder of all snapshots
    :param before: str or None, ISO time to cut the data at, everything when None
    :returns: Path, the new snapshot folder
    """
    db = _connect()
    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    target = out_dir / date
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"snapshot {target} already exists")
    target.mkdir(parents=True, exist_ok=True)

    exported_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "snapshot_date": date,
        "exported_at": exported_at,
        "cutoff": before,
        "reference_time": when(before).isoformat() if before else exported_at,
        "git_sha": _git_sha(),
        "db_name": db.name,
        "collections": {},
    }
    docs = {name: list(db[name].find({})) for name in COLLECTIONS}
    if before:
        docs = as_of(docs, when(before))
    for name in COLLECTIONS:
        df, json_cols = _flatten(docs[name])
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
    ex.add_argument("--date", default=None, help="snapshot folder name, today when omitted")
    ex.add_argument("--before", default=None, help="ISO time to cut the data at, such as 2026-12-06T17:49:07Z")
    sub.add_parser("info")
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.date, before=args.before)
    else:
        print((latest_snapshot() / "manifest.json").read_text())


if __name__ == "__main__":
    main()
