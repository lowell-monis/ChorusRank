"""Text normalization for near-duplicate detection.

Two normalized forms are produced for each post:

* ``display_text``: readable cleanup (Unicode NFKC, invisible characters removed,
  whitespace collapsed). Case and emoji are kept. Use it for the prototype UI.
* ``norm_text``: the form for hashing and MinHash shingling. Links and mentions
  become placeholder tokens, emoji are removed (and kept as entities), text is
  case-folded, punctuation is stripped and, optionally, digit runs are masked.

Bluesky facets carry *UTF-8 byte* offsets, so link and mention spans are
replaced on the encoded bytes before any other change to the text. Regexes then
catch links and mentions that have no facet (older clients, bridged posts).
"""
from __future__ import annotations

import hashlib
import unicodedata

import regex as re

URL_TOKEN = "xxurlxx"
MENTION_TOKEN = "xxmentionxx"
PLACEHOLDERS = {URL_TOKEN, MENTION_TOKEN}

_INVISIBLE = re.compile(r"[­​-‏‪-‮⁠-⁤﻿]")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
# Bluesky clients display links shortened ("example.com/some/pa..."), so bare
# domains are masked too. Only used for masking, never for entity extraction.
_BARE_DOMAIN_RE = re.compile(
    r"(?<![\w@.])(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|co|app|social|news|"
    r"info|me|us|uk|ca|de|fr|ly|gl|gg|tv|xyz|link|site|online|blog|dev)"
    r"(?:/\S*)?(?!\w)",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"(?<![\w])@[a-z0-9][a-z0-9.-]*\.[a-z0-9-]+", re.IGNORECASE)
_VARIATION = re.compile(r"[︀-️⃣]|\p{Emoji_Modifier}")
_EMOJI_GRAPHEME =re.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}")
_GRAPHEME = re.compile(r"\X")
_PUNCT = re.compile(r"[\p{P}\p{S}]+")
_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")

FACET_LINK = "app.bsky.richtext.facet#link"
FACET_MENTION = "app.bsky.richtext.facet#mention"
FACET_TAG = "app.bsky.richtext.facet#tag"


def apply_facets(text: str, facets) -> tuple[str, int]:
    """Replace link and mention facet spans with placeholder tokens.

    Returns the new text and the number of facets that had unusable offsets
    (out of range, overlapping, or splitting a multi-byte character).
    """
    if not text or not facets:
        return text or "", 0
    raw = text.encode("utf-8")
    spans = []
    bad = 0
    for f in facets:
        if not isinstance(f, dict):
            continue
        idx = f.get("index") or {}
        s, e = idx.get("byteStart"), idx.get("byteEnd")
        types = {ft.get("$type") for ft in (f.get("features") or []) if isinstance(ft, dict)}
        if FACET_LINK in types:
            token = URL_TOKEN
        elif FACET_MENTION in types:
            token = MENTION_TOKEN
        else:
            continue  # hashtags stay in the text; they carry meaning
        if not isinstance(s, int) or not isinstance(e, int) or not (0 <= s < e <= len(raw)):
            bad += 1
            continue
        spans.append((s, e, token))

    spans.sort()
    out, pos = [], 0
    for s, e, token in spans:
        if s < pos:          # overlaps the previous facet
            bad += 1
            continue
        try:
            raw[s:e].decode("utf-8")   # offsets must fall on character boundaries
        except UnicodeDecodeError:
            bad += 1
            continue
        out.append(raw[pos:s])
        out.append(f" {token} ".encode())
        pos = e
    out.append(raw[pos:])
    return b"".join(out).decode("utf-8", errors="replace"), bad


def extract_emoji(text: str) -> list[str]:
    return [g for g in _GRAPHEME.findall(text) if _EMOJI_GRAPHEME.search(g)]


def _strip_emoji(text: str) -> str:
    return "".join(" " if _EMOJI_GRAPHEME.search(g) else g for g in _GRAPHEME.findall(text))


def display_clean(text: str | None) -> str:
    if not isinstance(text, str) or not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _INVISIBLE.sub("", t)
    return _WS.sub(" ", t).strip()


def normalize(text: str | None, facets=None, *, mask_numbers: bool = True,
              drop_emoji: bool = True) -> dict:
    """Normalize one post. Returns norm_text, emoji, token counts, facet errors."""
    if not isinstance(text, str) or not text:
        return {"norm_text": "", "emoji": [], "n_tokens": 0,
                "n_content_tokens": 0, "facet_errors": 0}
    t, bad = apply_facets(text, facets)
    t = _INVISIBLE.sub("", t)
    # Emoji come out before NFKC, which would otherwise turn some of them
    # into punctuation (‼️ -> "!!" + a stray variation selector).
    emoji = extract_emoji(t)
    if drop_emoji:
        t = _strip_emoji(t)
    t = unicodedata.normalize("NFKC", t)      # folds 𝐛𝐨𝐥𝐝 / ｆｕｌｌｗｉｄｔｈ tricks
    t = _VARIATION.sub("", t)
    t = _URL_RE.sub(f" {URL_TOKEN} ", t)
    t = _BARE_DOMAIN_RE.sub(f" {URL_TOKEN} ", t)
    t = _MENTION_RE.sub(f" {MENTION_TOKEN} ", t)
    t = t.casefold()
    t = _PUNCT.sub(" ", t)
    if mask_numbers:
        t = _DIGITS.sub("0", t)
    t = _WS.sub(" ", t).strip()
    tokens = t.split()
    return {
        "norm_text": t,
        "emoji": emoji,
        "n_tokens": len(tokens),
        "n_content_tokens": sum(tok not in PLACEHOLDERS for tok in tokens),
        "facet_errors": bad,
    }


def content_hash(norm_text: str, n_content_tokens: int, min_tokens: int) -> str | None:
    """Exact-duplicate key. Very short posts ("lol", a bare link) get None so they
    don't form huge meaningless duplicate groups."""
    if n_content_tokens < min_tokens:
        return None
    return hashlib.sha1(norm_text.encode("utf-8")).hexdigest()[:16]
