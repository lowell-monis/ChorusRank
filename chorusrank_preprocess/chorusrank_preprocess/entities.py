"""Entity extraction (URLs, domains, hashtags, mentions, emoji) and interaction
links (reply, quote, repost, mention) between accounts."""
from __future__ import annotations

import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

from .text import FACET_LINK, FACET_MENTION, FACET_TAG

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "igshid", "mc_cid", "mc_eid",
    "ref", "ref_src", "ref_url", "src", "cmpid", "s", "si", "feature", "share",
}
SHORTENERS = {
    "bit.ly", "t.co", "tinyurl.com", "ow.ly", "buff.ly", "goo.gl", "is.gd",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "lnkd.in", "dlvr.it",
    "trib.al", "rb.gy", "t.ly", "shorturl.com", "linktr.ee",
}


def canonical_url(u) -> tuple[str | None, str | None]:
    """Return (canonical_url, domain). Tracking parameters, fragments, `www.`
    and trailing slashes are removed so the same link shared with different
    tracking codes maps to one value."""
    if not isinstance(u, str) or not u.strip():
        return None, None
    u = u.strip().rstrip(".,;:!?)\"'…")
    if "://" not in u:
        u = "https://" + u
    try:
        parts = urlsplit(u)
    except ValueError:
        return None, None
    host = (parts.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return None, None
    for prefix in ("www.", "m.", "mobile."):
        if host.startswith(prefix):
            host = host[len(prefix):]
    port = parts.port
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    ]
    path = parts.path.rstrip("/") or ""
    canon = urlunsplit(("https", netloc, path, urlencode(sorted(query)), ""))
    return canon, host


def norm_tag(t) -> str | None:
    if not isinstance(t, str):
        return None
    t = unicodedata.normalize("NFKC", t).lstrip("#＃").strip().casefold()
    return t or None


def _facet_values(facets, ftype: str, key: str) -> list[str]:
    vals = []
    for f in facets or []:
        if not isinstance(f, dict):
            continue
        for feat in f.get("features") or []:
            if isinstance(feat, dict) and feat.get("$type") == ftype and feat.get(key):
                vals.append(feat[key])
    return vals


def _embed_urls(embed) -> list[str]:
    """Link-card URLs: plain external embeds and record-with-media embeds."""
    if not isinstance(embed, dict):
        return []
    urls = []
    for container in (embed, embed.get("media")):
        if isinstance(container, dict):
            ext = container.get("external")
            if isinstance(ext, dict) and ext.get("uri"):
                urls.append(ext["uri"])
    return urls


def _as_list(x) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    try:  # numpy arrays from parquet / pandas
        return list(x)
    except TypeError:
        return [x]


def extract_post_entities(posts: pd.DataFrame, handle_to_did: dict[str, str]) -> pd.DataFrame:
    """One row per (post, entity). Entity types: url, domain, hashtag,
    mention, emoji. Each value appears at most once per post."""
    rows = []
    cols = ["event_id", "did", "ts", "facets", "urls", "embed", "tags",
            "raw_payload__record__tags", "mentions", "emoji"]
    for r in posts[cols].itertuples(index=False):
        seen = set()

        def add(etype, value, source):
            if value and (etype, value) not in seen:
                seen.add((etype, value))
                rows.append((r.event_id, r.did, r.ts, etype, value, source))

        facets = _as_list(r.facets)
        url_sources = (
            [(u, "facet") for u in _facet_values(facets, FACET_LINK, "uri")]
            + [(u, "urls_field") for u in _as_list(r.urls)]
            + [(u, "embed_card") for u in _embed_urls(r.embed)]
        )
        for u, src in url_sources:
            canon, host = canonical_url(u)
            add("url", canon, src)
            add("domain", host, src)

        for t in _facet_values(facets, FACET_TAG, "tag"):
            add("hashtag", norm_tag(t), "facet")
        for t in _as_list(r.tags) + _as_list(r.raw_payload__record__tags):
            add("hashtag", norm_tag(t), "tags_field")

        for d in _facet_values(facets, FACET_MENTION, "did"):
            add("mention", d, "facet")
        for m in _as_list(r.mentions):
            if isinstance(m, str):
                m = m.strip().lstrip("@").lower()
                did = m if m.startswith("did:") else handle_to_did.get(m)
                add("mention", did or f"handle:{m}", "mentions_field")

        for e in _as_list(r.emoji):
            add("emoji", e, "text")

    ent = pd.DataFrame(rows, columns=["event_id", "did", "ts", "entity_type", "value", "source"])
    ent["is_shortener"] = (ent["entity_type"] == "domain") & ent["value"].isin(SHORTENERS)
    return ent


def build_interactions(posts: pd.DataFrame, entities: pd.DataFrame) -> pd.DataFrame:
    """Directed account-to-account links: src_did acted on dst_did."""
    frames = []
    spec = [
        ("reply", "reply_parent_did", "reply_parent_uri"),
        ("quote", "quote_did", "quote_uri"),
        ("repost", "reposted_did", "reposted_uri"),
    ]
    base = ["event_id", "did", "ts", "is_deleted"]
    for itype, did_col, uri_col in spec:
        sub = posts.loc[posts[did_col].notna(), base + [did_col, uri_col]]
        frames.append(pd.DataFrame({
            "event_id": sub["event_id"], "src_did": sub["did"],
            "dst_did": sub[did_col], "dst_uri": sub[uri_col],
            "type": itype, "ts": sub["ts"], "src_deleted": sub["is_deleted"],
        }))
    men = entities.loc[(entities["entity_type"] == "mention")
                       & entities["value"].str.startswith("did:")]
    deleted = posts.set_index("event_id")["is_deleted"]
    frames.append(pd.DataFrame({
        "event_id": men["event_id"], "src_did": men["did"], "dst_did": men["value"],
        "dst_uri": None, "type": "mention", "ts": men["ts"],
        "src_deleted": men["event_id"].map(deleted).fillna(False).astype(bool),
    }))
    inter = pd.concat(frames, ignore_index=True)
    inter["is_self"] = inter["src_did"] == inter["dst_did"]
    return inter.sort_values("ts", kind="stable").reset_index(drop=True)
