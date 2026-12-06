"""
Recover true repost times for the repost events in the snapshot.

getRepostedBy returns no repost time, so the stored created_at of a repost is the reposter's profile time.
Each repost is also a record in the reposter's own repository with its real createdAt. This script finds
each reposter's hosting server (PDS) through their DID document, pages through their repost records with
listRecords, and matches the reposted post. Read only. Results go to a local file and Atlas is not changed.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from chorusrank import snapshot

ROOT = Path(__file__).resolve().parents[1]
PLC = "https://plc.directory"


class RepoClient:
    """
    Minimal read-only client for DID resolution and repository listing.

    :param delay: float, pause between requests in seconds
    :param timeout: float, request timeout in seconds
    """

    def __init__(self, delay: float = 0.1, timeout: float = 15):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "research-client/0.1"
        self.delay, self.timeout = delay, timeout

    def _get_json(self, url: str, params: dict | None = None) -> tuple[int, dict | None]:
        """
        GET a URL and parse JSON.

        :param url: str, address
        :param params: dict or None, query parameters
        :returns: (int, dict or None), HTTP status, 0 on network failure, and the body when it is JSON
        """
        time.sleep(self.delay)
        try:
            r = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException:
            return 0, None
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, None

    def pds(self, did: str) -> str | None:
        """
        Hosting server of an account, read from its DID document.

        :param did: str, did:plc or did:web identifier
        :returns: str or None, PDS base URL, None when the DID cannot be resolved
        """
        url = f"{PLC}/{did}" if did.startswith("did:plc:") else f"https://{did.removeprefix('did:web:')}/.well-known/did.json"
        status, doc = self._get_json(url)
        if status != 200 or not doc:
            return None
        for svc in doc.get("service", []):
            if svc.get("id", "").endswith("#atproto_pds"):
                return svc.get("serviceEndpoint", "").rstrip("/")
        return None

    def find_reposts(self, pds: str, did: str, subjects: set[str], max_pages: int) -> tuple[dict, str]:
        """
        Page through an account's repost records, newest first, until every subject is found.

        :param pds: str, PDS base URL
        :param did: str, account DID
        :param subjects: set of str, at URIs of the reposted posts
        :param max_pages: int, maximum pages of 100 records
        :returns: (dict, str), createdAt per found subject and an outcome label
        """
        found, cursor = {}, None
        for _ in range(max_pages):
            params = {"repo": did, "collection": "app.bsky.feed.repost", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            status, body = self._get_json(f"{pds}/xrpc/com.atproto.repo.listRecords", params)
            if status != 200 or body is None:
                return found, "repo_unavailable" if status in (400, 404) else f"error_{status}"
            for rec in body.get("records", []):
                value = rec.get("value", {})
                subject = value.get("subject", {}).get("uri")
                if subject in subjects and subject not in found:
                    found[subject] = value.get("createdAt")
            cursor = body.get("cursor")
            if len(found) == len(subjects) or not cursor:
                return found, "searched"
        return found, "page_limit"


def backfill(reposts: pd.DataFrame, client: RepoClient, max_pages: int) -> pd.DataFrame:
    """
    Recover repost times for every reposter.

    :param reposts: DataFrame, repost events with event_id, did, reposted_uri
    :param client: RepoClient, API client
    :param max_pages: int, maximum pages of records per reposter
    :returns: DataFrame, event_id, did, reposted_uri, repost_created_at, outcome
    """
    rows = []
    for i, (did, g) in enumerate(reposts.groupby("did")):
        subjects = set(g["reposted_uri"])
        pds = client.pds(did)
        found, outcome = client.find_reposts(pds, did, subjects, max_pages) if pds else ({}, "did_unresolved")
        for _, r in g.iterrows():
            t = found.get(r["reposted_uri"])
            rows.append({"event_id": r["event_id"], "did": did, "reposted_uri": r["reposted_uri"],
                         "repost_created_at": t, "outcome": "found" if t else ("not_found" if outcome == "searched" else outcome)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1} reposters done")
    return pd.DataFrame(rows)


def main():
    """Load repost events from the snapshot, recover their times, and write the result."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--max-pages", type=int, default=30)
    args = ap.parse_args()

    snap = args.snapshot or snapshot.latest_snapshot().name
    events = snapshot.load("events", snap, parse_json=False)
    reposts = events[events.collection == "app.bsky.feed.repost"][["event_id", "did", "reposted_uri"]]
    out = backfill(reposts, RepoClient(), args.max_pages)

    path = ROOT / "data" / "processed" / "reposts" / snap / "repost_times.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    print(out["outcome"].value_counts().to_string())
    print(f"written to {path}")


if __name__ == "__main__":
    main()
