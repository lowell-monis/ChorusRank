"""Adds profile metadata and moderation labels to collected accounts through getProfiles."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import List, Optional, Set, Dict, Any

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from ..storage.schema import ProfileMetadata
from ..storage import get_storage


def parse_profile_labels(labels_list: List[dict], account_did: str) -> Dict[str, Any]:
    """
    Turn a profile's raw moderation labels into flag columns. Labels are short tags such as spam or
    !takedown attached by Bluesky or community labelers. Flags are substring matches, so they are loose.

    :param labels_list: list of dict, raw labels from the profile
    :param account_did: str, the account's DID, used to tell self labels from labeler labels
    :returns: dict, raw labels, label values, label sources, and boolean flag columns
    """
    if not labels_list:
        return {
            "raw_labels": [],
            "label_values": [],
            "label_sources": [],
            "has_moderation_labels": False,
            "label_flag_suspend": False,
            "label_flag_takedown": False,
            "label_flag_spam": False,
            "label_flag_warn": False,
            "label_flag_hide": False,
            "label_flag_bot": False,
            "is_self_labeled": False,
            "is_self_declared_bot": False,
        }

    label_values: List[str] = []
    label_sources: List[str] = []
    is_self = False
    is_self_bot = False
    has_bot_label = False

    for lbl in labels_list:
        if not isinstance(lbl, dict):
            continue
        val = lbl.get("val", "")
        src = lbl.get("src", "")
        if val:
            label_values.append(val)
            if "bot" in val.lower():
                has_bot_label = True
                if src == account_did:
                    is_self_bot = True
        if src:
            label_sources.append(src)
        if src == account_did:
            is_self = True

    lower_vals = [v.lower() for v in label_values]
    joined = " ".join(lower_vals)

    return {
        "raw_labels": labels_list,
        "label_values": label_values,
        "label_sources": list(dict.fromkeys(label_sources)),
        "has_moderation_labels": len(label_values) > 0,
        "label_flag_suspend": "!suspend" in joined or "suspend" in joined,
        "label_flag_takedown": "!takedown" in joined or "takedown" in joined,
        "label_flag_spam": "spam" in joined or "scam" in joined,
        "label_flag_warn": "!warn" in joined or "warn" in joined,
        "label_flag_hide": "!hide" in joined or "hide" in joined,
        "label_flag_bot": has_bot_label,
        "is_self_labeled": is_self,
        "is_self_declared_bot": is_self_bot,
    }


class ProfileEnricher:
    """
    Fetches profiles for accounts that have none yet and stores them.

    :param base_url: str, XRPC base address
    :param storage: storage backend or None, the default backend when None
    :param batch_size: int, DIDs per request, at most 25
    :param delay_sec: float, pause between requests
    """

    def __init__(
        self,
        base_url: str = "https://public.api.bsky.app/xrpc",
        storage=None,
        batch_size: int = 25,
        delay_sec: float = 0.15,
    ):
        self.base_url = base_url.rstrip("/")
        self.storage = storage or get_storage()
        self.batch_size = min(25, max(1, batch_size))  # Max allowed by XRPC is 25
        self.delay_sec = delay_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "ChorusRank-Research/0.1.0"})

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(requests.RequestException),
    )
    def _fetch_batch_profiles(self, dids: List[str]) -> List[dict]:
        """
        Fetch up to 25 profiles in one request.

        :param dids: list of str, account DIDs
        :returns: list of dict, profiles returned by the API, missing accounts are absent
        """
        url = f"{self.base_url}/app.bsky.actor.getProfiles"
        params = [("actors", did) for did in dids]
        resp = self.session.get(url, params=params, timeout=15)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 10))
            time.sleep(retry_after)
            resp.raise_for_status()
        resp.raise_for_status()
        return resp.json().get("profiles", [])

    def enrich_unprofiled_accounts(self, max_accounts: Optional[int] = None) -> int:
        """
        Find DIDs seen in events without a profile and enrich them in batches.

        :param max_accounts: int or None, cap on accounts processed, all when None
        :returns: int, profiles saved
        """
        all_dids = self.storage.get_distinct_dids()
        already_enriched = self.storage.get_already_enriched_dids()

        pending_dids = [did for did in all_dids if did not in already_enriched]
        if max_accounts:
            pending_dids = pending_dids[:max_accounts]

        total_pending = len(pending_dids)
        print(f"[Profile Enricher] Found {total_pending} accounts requiring metadata enrichment.")

        if total_pending == 0:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        enriched_count = 0
        batch_records: List[ProfileMetadata] = []

        # Process in chunks of 25
        for i in range(0, total_pending, self.batch_size):
            chunk = pending_dids[i : i + self.batch_size]
            try:
                raw_profiles = self._fetch_batch_profiles(chunk)
            except Exception as e:
                print(f"[Profile Enricher] Error fetching batch starting at {i}: {e}")
                time.sleep(2)
                continue

            for p in raw_profiles:
                account_did = p.get("did", "")
                raw_labels = p.get("labels", []) or []
                label_info = parse_profile_labels(raw_labels, account_did)

                rec = ProfileMetadata(
                    did=account_did,
                    handle=p.get("handle", ""),
                    display_name=p.get("displayName"),
                    description=p.get("description"),
                    created_at=p.get("createdAt") or p.get("indexedAt"),
                    followers_count=p.get("followersCount", 0),
                    follows_count=p.get("followsCount", 0),
                    posts_count=p.get("postsCount", 0),
                    has_avatar=bool(p.get("avatar")),
                    has_banner=bool(p.get("banner")),
                    raw_labels=label_info["raw_labels"],
                    label_values=label_info["label_values"],
                    label_sources=label_info["label_sources"],
                    has_moderation_labels=label_info["has_moderation_labels"],
                    label_flag_suspend=label_info["label_flag_suspend"],
                    label_flag_takedown=label_info["label_flag_takedown"],
                    label_flag_spam=label_info["label_flag_spam"],
                    label_flag_warn=label_info["label_flag_warn"],
                    label_flag_hide=label_info["label_flag_hide"],
                    label_flag_bot=label_info["label_flag_bot"],
                    is_self_labeled=label_info["is_self_labeled"],
                    is_self_declared_bot=label_info["is_self_declared_bot"],
                    enriched_at=now_iso,
                    raw_profile=p,
                )
                batch_records.append(rec)

            enriched_count += len(raw_profiles)

            # Flush periodically
            if len(batch_records) >= 500:
                self.storage.save_profiles(batch_records)
                print(f"[Profile Enricher] Saved batch of {len(batch_records)} profiles (Total: {enriched_count})")
                batch_records = []

            time.sleep(self.delay_sec)

        if batch_records:
            self.storage.save_profiles(batch_records)
            print(f"[Profile Enricher] Final save: {len(batch_records)} profiles")

        print(f"[Profile Enricher] Enrichment complete. Successfully profiled {enriched_count} accounts.")
        return enriched_count
