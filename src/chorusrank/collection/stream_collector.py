"""
Live collection from the Bluesky Jetstream firehose, a websocket feed of every public post and repost,
with keyword filtering and deterministic per-account sampling.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from typing import List, Optional

import websockets

from .api_collector import (
    clean_post_text,
    extract_entities_and_edges,
    is_english_post,
    is_text_heavy_and_valid,
    contains_target_keywords,
    TARGET_KEYWORDS_POOL,
)
from ..storage.schema import RawEventRecord
from ..storage import get_storage


class JetstreamStreamCollector:
    """
    Streams posts and reposts from Jetstream and saves the ones that pass the filters.

    :param jetstream_uri: str, Jetstream websocket address
    :param wanted_collections: list of str or None, record types to receive, posts and reposts when None
    :param sample_modulo: int, keep one account in this many, 1 keeps all
    :param batch_flush_size: int, events buffered before each save
    :param filter_keywords: list of str or None, keywords a post must contain, no filter when None
    :param require_english: bool, drop posts that are not English
    :param require_text_heavy: bool, drop posts with too little text
    :param storage: storage backend or None, the default backend when None
    """

    def __init__(
        self,
        jetstream_uri: str = "wss://jetstream2.us-east.bsky.network/subscribe",
        wanted_collections: Optional[List[str]] = None,
        sample_modulo: int = 1,  # 1 = 100% of matching events, 10 = 10% sampling
        batch_flush_size: int = 500,
        filter_keywords: Optional[List[str]] = None,
        require_english: bool = True,
        require_text_heavy: bool = True,
        storage=None,
    ):
        self.base_uri = jetstream_uri
        self.wanted_collections = wanted_collections or [
            "app.bsky.feed.post",
            "app.bsky.feed.repost",
        ]
        self.sample_modulo = max(1, sample_modulo)
        self.batch_flush_size = batch_flush_size
        self.filter_keywords = filter_keywords
        self.require_english = require_english
        self.require_text_heavy = require_text_heavy
        self.storage = storage or get_storage()
        self.running = False

    def _should_sample(self, did: str) -> bool:
        """
        Whether an account falls in the sample. Based on a hash of the DID, so the same accounts are always kept.

        :param did: str, account DID
        :returns: bool, True when the account is sampled
        """
        if self.sample_modulo <= 1:
            return True
        hash_val = int(hashlib.md5(did.encode("utf-8")).hexdigest()[:8], 16)
        return (hash_val % self.sample_modulo) == 0

    def _build_ws_url(self, cursor_us: Optional[int] = None) -> str:
        """
        Websocket address with collection filters and an optional resume cursor.

        :param cursor_us: int or None, resume time in microseconds
        :returns: str, subscription URL
        """
        query_params = [f"wantedCollections={col}" for col in self.wanted_collections]
        if cursor_us:
            query_params.append(f"cursor={cursor_us}")
        return f"{self.base_uri}?{'&'.join(query_params)}"

    async def stream_indefinitely(self, max_events: Optional[int] = None) -> None:
        """
        Connect to Jetstream, filter events, and save them in batches, reconnecting on errors.

        :param max_events: int or None, stop after this many saved events, run forever when None
        """
        self.running = True
        event_buffer: List[RawEventRecord] = []
        total_processed = 0
        total_streamed = 0
        last_cursor_us: Optional[int] = None

        has_kw_filter = self.filter_keywords is not None and len(self.filter_keywords) > 0
        stratum_tag = "stream_keyword" if has_kw_filter else "baseline"

        print(f"[Jetstream Streamer] Subscribing to: {self.wanted_collections}")
        print(f"[Jetstream Streamer] Keyword filtering: {'ENABLED (' + str(len(self.filter_keywords)) + ' keywords)' if has_kw_filter else 'DISABLED (all posts)'}")
        print(f"[Jetstream Streamer] Sampling modulo: 1-in-{self.sample_modulo} ({100/self.sample_modulo:.1f}%)")
        print(f"[Jetstream Streamer] Content Filters: English={self.require_english} | Text-Heavy={self.require_text_heavy}")

        while self.running:
            url = self._build_ws_url(last_cursor_us)
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    print("[Jetstream Streamer] WebSocket connection established. Ingesting live firehose...")
                    async for raw_message in ws:
                        if not self.running:
                            break

                        try:
                            msg = json.loads(raw_message)
                        except json.JSONDecodeError:
                            continue

                        last_cursor_us = msg.get("time_us")
                        commit = msg.get("commit", {})
                        collection = commit.get("collection", "")
                        did = msg.get("did", "")
                        total_streamed += 1

                        if not did or not self._should_sample(did):
                            continue

                        rkey = commit.get("rkey", "")
                        if not rkey:
                            continue
                        record = commit.get("record", {}) or {}
                        now_iso = datetime.now(timezone.utc).isoformat()
                        post_text = record.get("text", "")
                        embed = record.get("embed")
                        langs = record.get("langs", [])

                        # Apply filters if it is a post
                        if collection == "app.bsky.feed.post":
                            if self.require_english and not is_english_post(post_text, langs):
                                continue
                            if self.require_text_heavy and not is_text_heavy_and_valid(post_text, embed):
                                continue
                            if has_kw_filter and not contains_target_keywords(post_text, self.filter_keywords):
                                continue

                        # Parse reply or repost pointers
                        reply = record.get("reply", {}) or {}
                        parent_uri = reply.get("parent", {}).get("uri")
                        root_uri = reply.get("root", {}).get("uri")
                        parent_did = parent_uri.split("/")[2] if parent_uri and parent_uri.startswith("at://") else None
                        root_did = root_uri.split("/")[2] if root_uri and root_uri.startswith("at://") else None

                        reposted_uri = None
                        reposted_did = None
                        if collection == "app.bsky.feed.repost":
                            subject = record.get("subject", {}) or {}
                            reposted_uri = subject.get("uri")
                            if reposted_uri and reposted_uri.startswith("at://"):
                                parts = reposted_uri.split("/")
                                if len(parts) >= 3:
                                    reposted_did = parts[2]

                        extracted = extract_entities_and_edges(record, embed)

                        event_id = f"repost_{did}_{rkey}" if collection == "app.bsky.feed.repost" else f"{did}_{rkey}"
                        event_rec = RawEventRecord(
                            event_id=event_id,
                            did=did,
                            rkey=rkey,
                            cid=commit.get("cid"),
                            created_at=record.get("createdAt", now_iso),
                            collected_at=now_iso,
                            collection=collection,
                            text=post_text,
                            clean_text=clean_post_text(post_text),
                            langs=langs,
                            urls=extracted["urls"],
                            domains=extracted["domains"],
                            tags=extracted["tags"],
                            mentions=extracted["mentions"],
                            char_length=len(post_text),
                            word_count=len(post_text.split()),
                            url_count=len(extracted["urls"]),
                            domain_count=len(extracted["domains"]),
                            tag_count=len(extracted["tags"]),
                            mention_count=len(extracted["mentions"]),
                            reply_parent_uri=parent_uri,
                            reply_parent_did=parent_did,
                            reply_root_uri=root_uri,
                            reply_root_did=root_did,
                            quote_uri=extracted["quote_uri"],
                            quote_did=extracted["quote_did"],
                            reposted_uri=reposted_uri,
                            reposted_did=reposted_did,
                            facets=record.get("facets", []),
                            embed=embed,
                            stratum=stratum_tag,
                            query_tag="live_stream",
                            post_uri=f"at://{did}/{collection}/{rkey}" if collection == "app.bsky.feed.post" else None,
                            like_count=0,
                            repost_count=0,
                            reply_count=0,
                            quote_count=0,
                            is_deleted=False,
                            last_checked_at=now_iso,
                            raw_payload=msg,
                        )

                        event_buffer.append(event_rec)
                        total_processed += 1

                        if len(event_buffer) >= self.batch_flush_size:
                            res = self.storage.save_raw_events(event_buffer, partition_name="stream")
                            print(f"[Jetstream Streamer] Flushed {len(event_buffer)} matching events (Total saved: {total_processed} | Firehose observed: {total_streamed})")
                            event_buffer = []

                        if max_events and total_processed >= max_events:
                            print(f"[Jetstream Streamer] Reached max_events target ({max_events}). Stopping.")
                            self.running = False
                            break

            except (websockets.ConnectionClosed, OSError, Exception) as exc:
                print(f"[Jetstream Streamer] Connection interrupted: {exc}. Reconnecting in 5s...")
                await asyncio.sleep(5)

        # Final buffer flush
        if event_buffer:
            res = self.storage.save_raw_events(event_buffer, partition_name="stream")
            print(f"[Jetstream Streamer] Final flush: saved {len(event_buffer)} events (Total saved: {total_processed})")
