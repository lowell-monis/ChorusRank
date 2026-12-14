"""
Unpack the full data archive and check it.

The analysis reads Parquet files that are not in git, because they hold real Bluesky handles. They are shared as
one zip archive. Its SHA-256 checksum, a fingerprint that changes if a single byte changes, is stored in
config/data_checksums.json together with the checksum of every file inside, so the archive can be checked before
it is used. That file holds no handles and is committed.

    uv run python -m chorusrank.archive unpack --file PATH    check the archive and unpack it into data/
    uv run python -m chorusrank.archive verify                check the unpacked files against the checksums
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from .paths import ROOT

CHECKSUMS = ROOT / "config" / "data_checksums.json"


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


def read_checksums() -> dict:
    """
    The recorded checksums, empty when none were recorded.

    :returns: dict, snapshot date to archive record
    """
    return json.loads(CHECKSUMS.read_text(encoding="utf-8")) if CHECKSUMS.exists() else {}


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
        raise SystemExit(f"checksum mismatch: expected {record['sha256']}, got {got}. The file is "
                         "incomplete or a different file.")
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


def main():
    """Run the chosen command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["unpack", "verify"])
    ap.add_argument("--snapshot", default="2026-12-06")
    ap.add_argument("--file", default=None, help="the zip file, for unpack")
    args = ap.parse_args()
    if args.command == "unpack":
        if not args.file:
            raise SystemExit("unpack needs --file")
        unpack(args.snapshot, Path(args.file))
    else:
        verify(args.snapshot)


if __name__ == "__main__":
    main()
