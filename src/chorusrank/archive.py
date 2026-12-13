"""
Share the frozen data, fetch it again, and write readable copies.

The analysis reads Parquet files that are not in git, because they hold real Bluesky handles. This module packs
them into one zip archive that the team hosts privately, lets anyone with the link download and check it with one
command, and writes plain CSV copies of every analysis table with a data dictionary.

    uv run python -m chorusrank.archive pack                  build the archive and record its checksum
    uv run python -m chorusrank.archive download --url URL    fetch, check, and unpack the archive
    uv run python -m chorusrank.archive verify                check the unpacked files against the checksums
    uv run python -m chorusrank.archive export-csv            CSV copies and data_dictionary.md

The archive holds the snapshot (data/snapshot/<date>/), the recovered repost times (data/processed/reposts/), the
hand-label files of the gold set for the batches the results use (data/processed/gold/<date>/ keys, packs and
adjudication files) and the status
part of the follow-up export used by the prospective test (data/followup/<date>/). Its SHA-256 checksum, a
fingerprint that changes if a single byte changes, is written to config/data_checksums.json together with the
checksum of every file inside, so a download can be checked before it is used. That file holds no handles and is
committed. The address of the archive is set with --url, or stored in the same file once the team has chosen where
to host it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from .paths import GRAPH_RUN, ROOT, SIMILARITY_RUN, snapshot_name, stage_dir
from .reproduce import FOLLOWUP, GOLD_BATCHES

CHECKSUMS = ROOT / "config" / "data_checksums.json"
DICTIONARY = ROOT / "config" / "data_dictionary.yaml"
DIST = ROOT / "dist"
GOLD_INPUTS = ("key*.csv", "annotator_*.xlsx", "adjudication*.xlsx")


def sha256(path: Path) -> str:
    """
    SHA-256 checksum of a file, read in blocks so large files fit in memory.

    :param path: Path, file
    :returns: str, hexadecimal checksum
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def used_batches() -> set[int]:
    """
    Gold batches the results use. Batches still being labelled stay out of the archive.

    :returns: set of int, batch numbers
    """
    return {int(b) for b in GOLD_BATCHES.split(",")}


def gold_batch(path: Path) -> int:
    """
    Batch number of a gold file, from the _batchN ending of its name, 1 when there is none.

    :param path: Path, gold file
    :returns: int, batch number
    """
    found = re.search(r"_batch(\d+)$", path.stem)
    return int(found.group(1)) if found else 1


def archive_files(snap: str) -> list[Path]:
    """
    Files that go into the archive, as paths relative to the repository root.

    :param snap: str, snapshot date
    :returns: list of Path, relative paths
    """
    folders = [ROOT / "data" / "snapshot" / snap, stage_dir("reposts", snap)]
    files = [p for folder in folders if folder.exists() for p in sorted(folder.rglob("*")) if p.is_file()]
    gold = stage_dir("gold", snap)
    files += sorted({p for pattern in GOLD_INPUTS for p in gold.glob(pattern) if gold_batch(p) in used_batches()})
    followup = ROOT / "data" / "followup" / FOLLOWUP
    files += [followup / name for name in ("manifest.json", "status_history.parquet") if (followup / name).exists()]
    return [p.relative_to(ROOT) for p in files]


def read_checksums() -> dict:
    """
    The recorded checksums, empty when none were recorded yet.

    :returns: dict, snapshot date to archive record
    """
    return json.loads(CHECKSUMS.read_text(encoding="utf-8")) if CHECKSUMS.exists() else {}


def pack(snap: str) -> Path:
    """
    Write the zip archive to dist/ and record its checksum and the checksum of every file in it.

    :param snap: str, snapshot date
    :returns: Path, the archive
    """
    files = archive_files(snap)
    DIST.mkdir(exist_ok=True)
    out = DIST / f"chorusrank_data_{snap}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.write(ROOT / rel, rel.as_posix())
    record = read_checksums()
    record[snap] = {"archive": out.name, "bytes": out.stat().st_size, "sha256": sha256(out),
                    "url": record.get(snap, {}).get("url"),
                    "files": {rel.as_posix(): sha256(ROOT / rel) for rel in files}}
    CHECKSUMS.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {out.stat().st_size / 1e6:.1f} MB, written to {out}")
    print(f"sha256 {record[snap]['sha256']}, recorded in {CHECKSUMS.relative_to(ROOT)}")
    return out


def download(snap: str, url: str | None) -> None:
    """
    Fetch the archive, check its checksum, unpack it into the repository, and check every file.

    :param snap: str, snapshot date
    :param url: str or None, address of the archive, the recorded one when None
    """
    record = read_checksums().get(snap)
    if record is None:
        raise SystemExit(f"no checksum recorded for {snap} in {CHECKSUMS}")
    url = url or record.get("url")
    if not url:
        raise SystemExit("no address given, pass --url with the link the team shared")
    DIST.mkdir(exist_ok=True)
    target = DIST / record["archive"]
    print(f"downloading to {target}")
    with urllib.request.urlopen(url) as response, open(target, "wb") as f:
        shutil.copyfileobj(response, f)
    unpack(snap, target)


def unpack(snap: str, archive: Path) -> None:
    """
    Check an archive's checksum and unpack it into the repository. Only the files listed in the checksum record
    are written, so the archive cannot place files anywhere else.

    :param snap: str, snapshot date
    :param archive: Path, the zip file
    """
    record = read_checksums()[snap]
    got = sha256(archive)
    if got != record["sha256"]:
        raise SystemExit(f"checksum mismatch: expected {record['sha256']}, got {got}. The download is "
                         "incomplete or a different file. Download it again.")
    with zipfile.ZipFile(archive) as z:
        for name in record["files"]:
            z.extract(name, ROOT)
    verify(snap)


def verify(snap: str) -> None:
    """
    Check every unpacked file against its recorded checksum and stop at the first problem.

    :param snap: str, snapshot date
    """
    files = read_checksums()[snap]["files"]
    bad = [name for name, digest in files.items() if not (ROOT / name).exists() or sha256(ROOT / name) != digest]
    if bad:
        raise SystemExit(f"{len(bad)} files missing or different, first: {bad[0]}")
    print(f"all {len(files)} files present and identical to the recorded checksums")


def tables(snap: str) -> dict[str, Path]:
    """
    The analysis tables written as CSV, by the name of the CSV file.

    :param snap: str, snapshot date
    :returns: dict, table name to Parquet path
    """
    pp = stage_dir("pp", snap)
    out = {name: pp / f"{name}.parquet" for name in (
        "posts", "accounts", "labels", "post_entities", "interactions", "content_groups", "status_timeline",
        "account_labels_raw", "activity_buckets")}
    out["near_duplicate_posts"] = stage_dir("similarity", snap, SIMILARITY_RUN) / "posts.parquet"
    out["coactivity_edges"] = stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet"
    out["communities"] = stage_dir("graph", snap, GRAPH_RUN) / "communities.parquet"
    out["cluster_timing_test"] = stage_dir("significance", snap, GRAPH_RUN) / "nd_clusters.parquet"
    out["account_timing_test"] = stage_dir("significance", snap, GRAPH_RUN) / "accounts.parquet"
    out["features"] = stage_dir("features", snap) / "features.parquet"
    out["account_scores"] = stage_dir("models", snap, "y_strict") / "all_scores.parquet"
    return out


def readable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Copy of a table that CSV can hold: lists, arrays and dictionaries become JSON text, times become ISO 8601
    text with their time zone, and inside text carriage returns become plain line breaks and null characters are
    removed, since the CSV writer cannot store them.

    :param df: DataFrame, table
    :returns: DataFrame, converted copy
    """
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].map(lambda t: t.isoformat() if pd.notna(t) else "")
        elif df[c].dtype == object and df[c].map(lambda v: isinstance(v, (list, dict, tuple)) or
                                                 hasattr(v, "tolist")).any():
            df[c] = df[c].map(lambda v: json.dumps(v.tolist() if hasattr(v, "tolist") else v, default=str)
                              if v is not None else "")
        elif df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
                                  if isinstance(v, str) else v)
    return df


def export_csv(snap: str) -> Path:
    """
    Write every analysis table as CSV to data/export/<snapshot>/ with data_dictionary.md beside them. The copies
    hold real handles, so data/export/ is kept out of git like the rest of data/.

    :param snap: str, snapshot date
    :returns: Path, output folder
    """
    out = ROOT / "data" / "export" / snap
    out.mkdir(parents=True, exist_ok=True)
    dictionary = yaml.safe_load(DICTIONARY.read_text(encoding="utf-8"))
    columns, described = dictionary["columns"], dictionary["tables"]
    lines = ["# Data dictionary", "", f"Snapshot {snap}. One CSV file per table. Lists are written as JSON text, "
             "times as ISO 8601 text in Coordinated Universal Time. A blank cell is a missing value.", ""]
    undocumented = []
    for name, path in tables(snap).items():
        if not path.exists():
            print(f"skipped {name}, {path} not found, run the pipeline first")
            continue
        df = pd.read_parquet(path)
        if df.index.name and df.index.name not in df.columns:
            df = df.reset_index()
        readable(df).to_csv(out / f"{name}.csv", index=False)
        lines += [f"## {name}.csv", "", described.get(name, ""), "", f"{len(df):,} rows.", "",
                  "| column | type | meaning |", "|---|---|---|"]
        for c in df.columns:
            meaning = columns.get(c)
            if meaning is None:
                undocumented.append(f"{name}.{c}")
            lines.append(f"| `{c}` | {df[c].dtype} | {(meaning or 'not yet described').strip()} |")
        lines.append("")
        print(f"{name}.csv {len(df):,} rows")
    (out / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
    if undocumented:
        print(f"{len(undocumented)} columns have no description in {DICTIONARY.name}: {undocumented[:10]}")
    print(f"written to {out}")
    return out


def main():
    """Run the chosen command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pack", "download", "unpack", "verify", "export-csv"])
    ap.add_argument("--snapshot", default="2026-12-06")
    ap.add_argument("--url", default=None, help="address of the archive for download")
    ap.add_argument("--file", default=None, help="a zip already downloaded by hand, for unpack")
    args = ap.parse_args()
    if args.command == "pack":
        pack(args.snapshot)
    elif args.command == "download":
        download(args.snapshot, args.url)
    elif args.command == "unpack":
        unpack(args.snapshot, Path(args.file))
    elif args.command == "verify":
        verify(args.snapshot)
    else:
        export_csv(snapshot_name(args.snapshot))


if __name__ == "__main__":
    main()
