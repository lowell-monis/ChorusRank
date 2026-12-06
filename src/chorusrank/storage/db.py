"""Local storage backend that writes Parquet files and queries them with DuckDB."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

import duckdb
import pandas as pd

from .schema import RawEventRecord, ProfileMetadata, AccountStatusRecord


def _sanitize_for_parquet(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    Encode nested dicts and lists as JSON strings so a record fits a flat Parquet row.

    :param d: dict, one record
    :returns: dict, copy with nested values encoded
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, (dict, list)):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = v
    return out


class ChorusStorage:
    """
    Local Parquet storage with DuckDB queries.

    :param raw_dir: str, folder for raw events
    :param enriched_dir: str, folder for profiles and status checks
    :param processed_dir: str, folder for derived data
    :param duckdb_path: str or None, DuckDB database file, in memory when None
    """

    def __init__(
        self,
        raw_dir: str = "data/raw",
        enriched_dir: str = "data/enriched",
        processed_dir: str = "data/processed",
        duckdb_path: Optional[str] = "data/chorusrank.duckdb",
    ):
        self.raw_dir = Path(raw_dir)
        self.enriched_dir = Path(enriched_dir)
        self.processed_dir = Path(processed_dir)
        self.duckdb_path = Path(duckdb_path) if duckdb_path else None

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.enriched_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.con = duckdb.connect(str(self.duckdb_path) if self.duckdb_path else ":memory:")

    def save_raw_events(self, events: List[RawEventRecord], partition_name: Optional[str] = None, **kwargs) -> Path:
        """
        Write a batch of events to a new Parquet file.

        :param events: list of RawEventRecord, events to save
        :param partition_name: str or None, label added to the file name
        :returns: Path, file written
        """
        if not events:
            return self.raw_dir

        date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        timestamp = int(datetime.now(timezone.utc).timestamp())
        part = f"_{partition_name}" if partition_name else ""
        filename = f"events_{date_str}{part}_{timestamp}.parquet"
        file_path = self.raw_dir / filename

        dicts = [_sanitize_for_parquet(e.model_dump()) for e in events]
        df = pd.DataFrame(dicts)
        df.to_parquet(file_path, index=False, engine="pyarrow")
        return file_path

    def save_profiles(self, profiles: List[ProfileMetadata], **kwargs) -> Path:
        """
        Write a batch of profiles to a new Parquet file.

        :param profiles: list of ProfileMetadata, profiles to save
        :returns: Path, file written
        """
        if not profiles:
            return self.enriched_dir

        timestamp = int(datetime.now(timezone.utc).timestamp())
        file_path = self.enriched_dir / f"profiles_{timestamp}.parquet"

        dicts = [_sanitize_for_parquet(p.model_dump()) for p in profiles]
        df = pd.DataFrame(dicts)
        df.to_parquet(file_path, index=False, engine="pyarrow")
        return file_path

    def save_status_checks(self, records: List[AccountStatusRecord], **kwargs) -> Path:
        """
        Write a batch of status checks to a new Parquet file.

        :param records: list of AccountStatusRecord, checks to save
        :returns: Path, file written
        """
        if not records:
            return self.enriched_dir

        date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        timestamp = int(datetime.now(timezone.utc).timestamp())
        file_path = self.enriched_dir / f"status_checks_{date_str}_{timestamp}.parquet"

        dicts = [_sanitize_for_parquet(r.model_dump()) for r in records]
        df = pd.DataFrame(dicts)
        df.to_parquet(file_path, index=False, engine="pyarrow")
        return file_path

    def get_distinct_dids(self) -> List[str]:
        """
        All account DIDs seen in the raw event files.

        :returns: list of str, distinct DIDs
        """
        parquet_files = list(self.raw_dir.glob("*.parquet"))
        if not parquet_files:
            return []

        query = f"""
            SELECT DISTINCT did 
            FROM read_parquet('{self.raw_dir}/*.parquet')
            WHERE did IS NOT NULL
        """
        res = self.con.execute(query).fetchall()
        return [row[0] for row in res]

    def get_already_enriched_dids(self) -> set[str]:
        """
        Account DIDs that already have a profile file.

        :returns: set of str, DIDs with profiles
        """
        profile_files = list(self.enriched_dir.glob("profiles_*.parquet"))
        if not profile_files:
            return set()

        query = f"""
            SELECT DISTINCT did 
            FROM read_parquet('{self.enriched_dir}/profiles_*.parquet')
        """
        res = self.con.execute(query).fetchall()
        return {row[0] for row in res}

    def get_dataset_summary(self) -> Dict[str, Any]:
        """
        Counts of events, accounts, and profiles in the local files.

        :returns: dict, summary counts
        """
        parquet_files = list(self.raw_dir.glob("*.parquet"))
        if not parquet_files:
            return {
                "storage_backend": "DuckDB/Parquet (Local)",
                "total_events": 0,
                "unique_dids": 0,
                "posts_count": 0,
                "reposts_count": 0,
                "earliest_event": None,
                "latest_event": None,
            }

        query = f"""
            SELECT 
                COUNT(*) as total_events,
                COUNT(DISTINCT did) as unique_dids,
                SUM(CASE WHEN collection LIKE '%post%' THEN 1 ELSE 0 END) as posts_count,
                SUM(CASE WHEN collection LIKE '%repost%' THEN 1 ELSE 0 END) as reposts_count,
                MIN(created_at) as earliest_event,
                MAX(created_at) as latest_event
            FROM read_parquet('{self.raw_dir}/*.parquet')
        """
        df = self.con.execute(query).df()
        res = df.to_dict(orient="records")[0]
        res["storage_backend"] = "DuckDB/Parquet (Local)"
        return res
