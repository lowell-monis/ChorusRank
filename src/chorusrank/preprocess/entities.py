"""
Entities in posts (links, domains, hashtags, mentions, emoji) and directed interactions between accounts
(reply, quote, repost, mention).
"""

from __future__ import annotations

import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

from .text import FACET_LINK, FACET_MENTION, FACET_TAG
from .util import as_list

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "igshid", "mc_cid", "mc_eid",
    "ref", "ref_src", "ref_url", "cmpid", "si", "feature", "share",
}
HOST_PREFIXES = ("www.", "m.", "mobile.")
HOST_ALIASES = {"youtu.be": "youtube.com", "twitter.com": "x.com"}
SHORTENERS = {
    "bit.ly", "t.co", "tinyurl.com", "ow.ly", "buff.ly", "goo.gl", "is.gd",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "lnkd.in", "dlvr.it",
    "trib.al", "rb.gy", "t.ly", "shorturl.com", "linktr.ee",
}
INTERACTION_COLUMNS = {"reply": ("reply_parent_did", "reply_parent_uri"),
                       "quote": ("quote_did", "quote_uri"),
                       "repost": ("reposted_did", "reposted_uri")}


def canonical_url(u) -> tuple[str | None, str | None]:
    """
    Canonical form of a link so variants of one link match. Drops tracking parameters, fragments, www and
    mobile prefixes, default ports, and trailing slashes, sorts the query, and maps host aliases.

    :param u: str or None, raw link, a missing scheme is treated as https
    :returns: (str or None, str or None), canonical link and its host, both None when unusable
    """
    if not isinstance(u, str) or not u.strip():
        return None, None
    u = u.strip().rstrip(".,;:!?)\"'…")
    if "://" not in u:
        u = "https://" + u
    try:
        parts = urlsplit(u)
        port = parts.port
    except ValueError:
        return None, None
    host = (parts.hostname or "").lower().rstrip(".")
    if "." not in host:
        return None, None
    for prefix in HOST_PREFIXES:
        host = host.removeprefix(prefix)
    host = HOST_ALIASES.get(host, host)
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS]
    return urlunsplit(("https", netloc, parts.path.rstrip("/"), urlencode(sorted(query)), "")), host


def norm_tag(t) -> str | None:
    """
    Normalized hashtag without the leading hash sign.

    :param t: str or None, raw hashtag
    :returns: str or None, case-folded tag, None when empty
    """
    if not isinstance(t, str):
        return None
    return unicodedata.normalize("NFKC", t).lstrip("#＃").strip().casefold() or None


def facet_values(facets, ftype: str, key: str) -> list[str]:
    """
    Values of one facet feature type, such as the uri of every link facet.

    :param facets: list of dict or None, facets from the post record
    :param ftype: str, feature type such as FACET_LINK
    :param key: str, feature field to read
    :returns: list of str, values in order
    """
    return [feat[key] for f in as_list(facets) if isinstance(f, dict)
            for feat in (f.get("features") or [])
            if isinstance(feat, dict) and feat.get("$type") == ftype and feat.get(key)]


def embed_urls(embed) -> list[str]:
    """
    Links from link cards, both plain external embeds and media embeds that carry a card.

    :param embed: dict or None, embed object from the post
    :returns: list of str, card links
    """
    if not isinstance(embed, dict):
        return []
    return [c["external"]["uri"] for c in (embed, embed.get("media"))
            if isinstance(c, dict) and isinstance(c.get("external"), dict) and c["external"].get("uri")]


def post_entities(r, handle_to_did: dict[str, str]):
    """
    Entities of one post as (type, value, source) triples, each value once per post.
    Mentions given as handles are mapped to DIDs when the handle is known.

    :param r: namedtuple, one posts row with facets, urls, embed, tags, raw_payload__record__tags, mentions, emoji
    :param handle_to_did: dict of str to str, lowercase handle to DID
    :returns: generator of (str, str, str), entity type, value, source
    """
    seen = set()

    def once(etype, value, source):
        if value and (etype, value) not in seen:
            seen.add((etype, value))
            yield etype, value, source

    facets = as_list(r.facets)
    links = ([(u, "facet") for u in facet_values(facets, FACET_LINK, "uri")]
             + [(u, "urls_field") for u in as_list(r.urls)]
             + [(u, "embed_card") for u in embed_urls(r.embed)])
    for u, src in links:
        canon, host = canonical_url(u)
        yield from once("url", canon, src)
        yield from once("domain", host, src)
    for t in facet_values(facets, FACET_TAG, "tag"):
        yield from once("hashtag", norm_tag(t), "facet")
    for t in as_list(r.tags) + as_list(r.raw_payload__record__tags):
        yield from once("hashtag", norm_tag(t), "tags_field")
    for d in facet_values(facets, FACET_MENTION, "did"):
        yield from once("mention", d, "facet")
    for m in as_list(r.mentions):
        if isinstance(m, str):
            m = m.strip().lstrip("@").lower()
            yield from once("mention", m if m.startswith("did:") else handle_to_did.get(m, f"handle:{m}"), "mentions_field")
    for e in as_list(r.emoji):
        yield from once("emoji", e, "text")


def extract_post_entities(posts: pd.DataFrame, handle_to_did: dict[str, str]) -> pd.DataFrame:
    """
    Entity table with one row per post and entity.

    :param posts: DataFrame, posts table
    :param handle_to_did: dict of str to str, lowercase handle to DID
    :returns: DataFrame, event_id, did, ts, entity_type, value, source, is_shortener
    """
    cols = ["event_id", "did", "ts", "facets", "urls", "embed", "tags", "raw_payload__record__tags", "mentions", "emoji"]
    rows = [(r.event_id, r.did, r.ts, *e) for r in posts[cols].itertuples(index=False)
            for e in post_entities(r, handle_to_did)]
    ent = pd.DataFrame(rows, columns=["event_id", "did", "ts", "entity_type", "value", "source"])
    ent["is_shortener"] = (ent["entity_type"] == "domain") & ent["value"].isin(SHORTENERS)
    return ent


def build_interactions(posts: pd.DataFrame, entities: pd.DataFrame) -> pd.DataFrame:
    """
    Directed links where src_did acted on dst_did by replying, quoting, reposting, or mentioning.

    :param posts: DataFrame, posts table
    :param entities: DataFrame, entity table
    :returns: DataFrame, event_id, src_did, dst_did, dst_uri, type, ts, src_deleted, is_self, sorted by ts
    """
    frames = []
    for itype, (did_col, uri_col) in INTERACTION_COLUMNS.items():
        sub = posts.loc[posts[did_col].notna()]
        frames.append(pd.DataFrame({"event_id": sub["event_id"], "src_did": sub["did"], "dst_did": sub[did_col],
                                    "dst_uri": sub[uri_col], "type": itype, "ts": sub["ts"],
                                    "src_deleted": sub["is_deleted"]}))
    men = entities.loc[(entities["entity_type"] == "mention") & entities["value"].str.startswith("did:")]
    deleted = posts.set_index("event_id")["is_deleted"]
    frames.append(pd.DataFrame({"event_id": men["event_id"], "src_did": men["did"], "dst_did": men["value"],
                                "dst_uri": None, "type": "mention", "ts": men["ts"],
                                "src_deleted": men["event_id"].map(deleted).fillna(False).astype(bool)}))
    inter = pd.concat(frames, ignore_index=True)
    inter["is_self"] = inter["src_did"] == inter["dst_did"]
    return inter.sort_values("ts", kind="stable").reset_index(drop=True)
