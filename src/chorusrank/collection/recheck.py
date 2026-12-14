"""Daily status probe of every collected account, recording takedowns, deactivations, and moderation labels over time."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

import requests

from ..storage.schema import AccountStatusRecord
from ..storage import get_storage


def classify_status_and_labels(
    status_code: Optional[int],
    data: Optional[Dict[str, Any]],
    raw_error: Optional[Dict[str, Any]],
    err_name: str,
    err_msg: str,
) -> Dict[str, Any]:
    """
    Map one getProfile response to an account status and label columns.
    Status is one of ACTIVE, TAKEDOWN, DEACTIVATED, NOT_FOUND, SPAM_LABEL and similar values, and the
    label columns mark strict takedown, broad inauthenticity, and churn.

    :param status_code: int or None, HTTP status of the request
    :param data: dict or None, profile JSON on success
    :param raw_error: dict or None, error JSON on failure
    :param err_name: str, error name from the API
    :param err_msg: str, error message from the API
    :returns: dict, status, raw labels, label values, label flags, and label_category
    """
    raw_labels: List[dict] = []
    label_values: List[str] = []

    # the account is active and the request returned 200
    if status_code == 200 and data:
        raw_labels = data.get("labels", []) or []
        label_values = [
            lbl.get("val") for lbl in raw_labels if isinstance(lbl, dict) and lbl.get("val")
        ]
        lower_vals = [v.lower() for v in label_values]
        joined = " ".join(lower_vals)

        has_suspend = "!suspend" in joined or "suspend" in joined
        has_takedown = "!takedown" in joined or "takedown" in joined
        has_spam = "spam" in joined or "scam" in joined

        has_bot = False
        is_self_bot = False
        account_did = data.get("did", "")
        for lbl in raw_labels:
            if isinstance(lbl, dict):
                v = str(lbl.get("val", "")).lower()
                s = str(lbl.get("src", ""))
                if "bot" in v:
                    has_bot = True
                    if s == account_did:
                        is_self_bot = True

        if has_suspend or has_takedown:
            status = "SUSPENDED_LABEL"
            cat = "ACTIVE_LABELED"
            strict_takedown = True
            broad_inauth = True
        elif has_spam:
            status = "SPAM_LABEL"
            cat = "ACTIVE_LABELED"
            strict_takedown = False
            broad_inauth = True
        elif len(label_values) > 0:
            status = "ACTIVE"
            cat = "ACTIVE_LABELED"
            strict_takedown = False
            broad_inauth = False
        else:
            status = "ACTIVE"
            cat = "ACTIVE_CLEAN"
            strict_takedown = False
            broad_inauth = False

        return {
            "status": status,
            "raw_labels": raw_labels,
            "label_values": label_values,
            "label_strict_takedown": strict_takedown,
            "label_broad_inauthentic": broad_inauth,
            "label_churn": False,
            "is_self_declared_bot": is_self_bot,
            "is_bot_labeled": has_bot,
            "label_category": cat,
        }

    # the account is inactive or the request failed
    lower_name = err_name.lower()
    lower_msg = err_msg.lower()

    if "takedown" in lower_name or "takedown" in lower_msg or "suspended" in lower_msg:
        status = "TAKEDOWN"
        cat = "TAKEDOWN"
        strict_takedown = True
        broad_inauth = True
        churn = False
    elif "deactivated" in lower_name or "deactivated" in lower_msg:
        status = "DEACTIVATED"
        cat = "DEACTIVATED"
        strict_takedown = False
        broad_inauth = True
        churn = True
    elif "not found" in lower_msg or "notfound" in lower_name:
        status = "NOT_FOUND"
        cat = "PURGED_OR_MISSING"
        strict_takedown = False
        broad_inauth = False
        churn = False
    elif status_code == 429:
        status = "RATE_LIMITED"
        cat = "UNKNOWN"
        strict_takedown = False
        broad_inauth = False
        churn = False
    else:
        status = "UNRECOGNIZED_ERROR"
        cat = "UNKNOWN"
        strict_takedown = False
        broad_inauth = False
        churn = False

    return {
        "status": status,
        "raw_labels": [],
        "label_values": [],
        "label_strict_takedown": strict_takedown,
        "label_broad_inauthentic": broad_inauth,
        "label_churn": churn,
        "is_self_declared_bot": False,
        "is_bot_labeled": False,
        "label_category": cat,
    }


class LongitudinalRechecker:
    """
    Probes every observed account once a day and stores status changes as transitions.

    :param base_url: str, XRPC base address
    :param storage: storage backend or None, the default backend when None
    :param delay_sec: float, pause between requests
    """

    def __init__(
        self,
        base_url: str = "https://api.bsky.app/xrpc",
        storage=None,
        delay_sec: float = 0.02,
    ):
        self.base_url = base_url.rstrip("/")
        self.storage = storage or get_storage()
        self.delay_sec = delay_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "ChorusRank-Research/0.1.0"})

    def check_did_status(self, did: str, known_handle: Optional[str] = None) -> AccountStatusRecord:
        """
        Probe one account with getProfile and classify the result.

        :param did: str, account DID
        :param known_handle: str or None, last known handle, kept when the profile is gone
        :returns: AccountStatusRecord, status and labels for today
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        check_date = now_iso[:10]
        url = f"{self.base_url}/app.bsky.actor.getProfile"

        try:
            resp = self.session.get(url, params={"actor": did}, timeout=10)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 10))
                time.sleep(retry_after)
                resp = self.session.get(url, params={"actor": did}, timeout=10)
            status_code = resp.status_code

            if status_code == 200:
                data = resp.json()
                clf = classify_status_and_labels(
                    status_code=200,
                    data=data,
                    raw_error=None,
                    err_name="",
                    err_msg="",
                )
                return AccountStatusRecord(
                    did=did,
                    handle=data.get("handle") or known_handle,
                    status=clf["status"],
                    status_code=200,
                    raw_labels=clf["raw_labels"],
                    label_values=clf["label_values"],
                    label_strict_takedown=clf["label_strict_takedown"],
                    label_broad_inauthentic=clf["label_broad_inauthentic"],
                    label_churn=clf["label_churn"],
                    label_category=clf["label_category"],
                    checked_at=now_iso,
                    check_date=check_date,
                    last_checked_at=now_iso,
                )

            # Capture complete error payload (e.g. AccountTakedown, AccountDeactivated)
            raw_payload = {}
            try:
                raw_payload = resp.json()
                err_name = raw_payload.get("error", "")
                err_msg = raw_payload.get("message", "")
            except Exception:
                err_name = resp.text
                err_msg = ""

            clf = classify_status_and_labels(
                status_code=status_code,
                data=None,
                raw_error=raw_payload,
                err_name=err_name,
                err_msg=err_msg,
            )

            return AccountStatusRecord(
                did=did,
                handle=known_handle,
                status=clf["status"],
                status_code=status_code,
                error_name=err_name,
                error_message=err_msg,
                raw_error=raw_payload if raw_payload else {"raw_text": resp.text},
                raw_labels=clf["raw_labels"],
                label_values=clf["label_values"],
                label_strict_takedown=clf["label_strict_takedown"],
                label_broad_inauthentic=clf["label_broad_inauthentic"],
                label_churn=clf["label_churn"],
                label_category=clf["label_category"],
                checked_at=now_iso,
                check_date=check_date,
                last_checked_at=now_iso,
            )

        except requests.RequestException as e:
            return AccountStatusRecord(
                did=did,
                handle=known_handle,
                status="NETWORK_ERROR",
                status_code=None,
                error_name="RequestException",
                error_message=str(e),
                raw_error={"exception": str(e)},
                label_strict_takedown=False,
                label_broad_inauthentic=False,
                label_churn=False,
                label_category="UNKNOWN",
                checked_at=now_iso,
                check_date=check_date,
                last_checked_at=now_iso,
            )

    def run_daily_recheck(self, sample_limit: Optional[int] = None) -> List[AccountStatusRecord]:
        """
        Probe all observed accounts and save their status records.

        :param sample_limit: int or None, cap on accounts probed, all when None
        :returns: list of AccountStatusRecord, today's records
        """
        dids = self.storage.get_distinct_dids()
        if sample_limit:
            dids = dids[:sample_limit]

        # Prefetch known handles so taken-down / deactivated accounts retain their identity
        handle_map: Dict[str, str] = {}
        if hasattr(self.storage, "profiles_col"):
            try:
                for doc in self.storage.profiles_col.find({"handle": {"$ne": None}}, {"did": 1, "handle": 1}):
                    d = doc.get("did")
                    h = doc.get("handle")
                    if d and h:
                        handle_map[d] = h
            except Exception:
                pass
        if hasattr(self.storage, "events_col") and len(handle_map) < len(dids):
            try:
                missing = [d for d in dids if d not in handle_map]
                for doc in self.storage.events_col.find({"did": {"$in": missing}, "handle": {"$ne": None}}, {"did": 1, "handle": 1}):
                    d = doc.get("did")
                    h = doc.get("handle")
                    if d and h and d not in handle_map:
                        handle_map[d] = h
            except Exception:
                pass

        print(f"[Longitudinal Rechecker] Starting daily probe for {len(dids)} accounts (Known handles cached: {len(handle_map)})...")
        records: List[AccountStatusRecord] = []
        takedowns_found = 0
        status_counts: Dict[str, int] = {}

        for i, did in enumerate(dids):
            rec = self.check_did_status(did, known_handle=handle_map.get(did))
            records.append(rec)
            status_counts[rec.status] = status_counts.get(rec.status, 0) + 1

            if rec.label_strict_takedown or rec.label_churn:
                takedowns_found += 1
                print(f"[Longitudinal Rechecker] Status flag: {did} -> {rec.status} (Category: {rec.label_category})")

            if len(records) >= 500:
                self.storage.save_status_checks(records)
                print(f"[Longitudinal Rechecker] Saved batch of {len(records)} status records (Progress: {i+1}/{len(dids)})")
                records = []

            time.sleep(self.delay_sec)

        if records:
            self.storage.save_status_checks(records)
            print(f"[Longitudinal Rechecker] Final save: {len(records)} records")

        print(f"[Longitudinal Rechecker] Finished probe across {len(dids)} accounts.")
        print(f"[Longitudinal Rechecker] Summary breakdown: {status_counts}")
        return records

    def refresh_post_metrics(self, sample_limit: Optional[int] = None, batch_size: int = 25) -> dict:
        """
        Refresh like and repost counts with getPosts and mark posts the API no longer returns as deleted.

        :param sample_limit: int or None, cap on posts checked, all when None
        :param batch_size: int, posts per request, at most 25
        :returns: dict, counts of updated and deleted posts
        """
        if not hasattr(self.storage, "get_post_uris"):
            print("[Post Metrics] Current storage backend does not support get_post_uris.")
            return {"updated": 0, "deleted": 0}

        post_uris = self.storage.get_post_uris(sample_limit=sample_limit)
        total_posts = len(post_uris)
        print(f"[Post Metrics] Starting engagement & deletion check across {total_posts} posts...")

        if total_posts == 0:
            return {"updated": 0, "deleted": 0}

        url = f"{self.base_url}/app.bsky.feed.getPosts"
        now_iso = datetime.now(timezone.utc).isoformat()
        total_updated = 0
        total_deleted = 0

        for i in range(0, total_posts, batch_size):
            chunk = post_uris[i : i + batch_size]
            params = [("uris", uri) for uri in chunk]

            try:
                resp = self.session.get(url, params=params, timeout=15)
                if resp.status_code == 429:
                    time.sleep(10)
                    resp = self.session.get(url, params=params, timeout=15)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                print(f"[Post Metrics] Error querying batch {i}: {e}")
                time.sleep(1)
                continue

            found_posts = {p.get("uri"): p for p in data.get("posts", [])}
            updates = []

            for requested_uri in chunk:
                if requested_uri in found_posts:
                    post_data = found_posts[requested_uri]
                    updates.append({
                        "post_uri": requested_uri,
                        "like_count": post_data.get("likeCount", 0),
                        "repost_count": post_data.get("repostCount", 0),
                        "reply_count": post_data.get("replyCount", 0),
                        "quote_count": post_data.get("quoteCount", 0),
                        "is_deleted": False,
                        "last_checked_at": now_iso,
                    })
                    total_updated += 1
                else:
                    # Post was deleted or taken down
                    updates.append({
                        "post_uri": requested_uri,
                        "is_deleted": True,
                        "last_checked_at": now_iso,
                    })
                    total_deleted += 1

            self.storage.update_post_metrics(updates)
            time.sleep(self.delay_sec)

        print(f"[Post Metrics] Complete: {total_updated} refreshed, {total_deleted} marked deleted.")
        return {"updated": total_updated, "deleted": total_deleted}
