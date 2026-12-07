"""
Text normalization for near-duplicate detection.

Each post gets two cleaned forms. display_text is for reading, with Unicode folded, invisible characters
removed, and whitespace collapsed, keeping case and emoji. norm_text is the form compared for similarity,
with links and mentions replaced by placeholder tokens, emoji removed and kept separately, case folded,
punctuation removed, and every digit run replaced by 0.

Bluesky marks links and mentions with facets, which are spans given as UTF-8 byte offsets into the text.
Those spans are replaced on the encoded bytes before anything else changes the text. Regular expressions
then catch links and mentions that have no facet.
"""

from __future__ import annotations

import hashlib
import unicodedata

import regex as re

URL_TOKEN = "xxurlxx"
MENTION_TOKEN = "xxmentionxx"
PLACEHOLDERS = {URL_TOKEN, MENTION_TOKEN}

FACET_LINK = "app.bsky.richtext.facet#link"
FACET_MENTION = "app.bsky.richtext.facet#mention"
FACET_TAG = "app.bsky.richtext.facet#tag"

_INVISIBLE = re.compile(r"[­​-‏‪-‮⁠-⁤﻿]")
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_BARE_DOMAIN = re.compile(
    r"(?<![\w@.])(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|co|app|social|news|"
    r"info|me|us|uk|ca|de|fr|ly|gl|gg|tv|xyz|link|site|online|blog|dev)"
    r"(?:/\S*)?(?!\w)",
    re.IGNORECASE,
)
_MENTION = re.compile(r"(?<![\w])@[a-z0-9][a-z0-9.-]*\.[a-z0-9-]+", re.IGNORECASE)
_VARIATION = re.compile(r"[︀-️⃣]|\p{Emoji_Modifier}")
_EMOJI = re.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}")
_GRAPHEME = re.compile(r"\X")
_PUNCT = re.compile(r"[\p{P}\p{S}]+")
_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")

EMPTY = {"norm_text": "", "emoji": [], "n_tokens": 0, "n_content_tokens": 0, "facet_errors": 0}


def facet_token(facet: dict) -> str | None:
    """
    Placeholder for a link or mention facet. Hashtag facets stay in the text because they carry meaning.

    :param facet: dict, one facet
    :returns: str or None, URL_TOKEN, MENTION_TOKEN, or None for other facets
    """
    types = {ft.get("$type") for ft in (facet.get("features") or []) if isinstance(ft, dict)}
    if FACET_LINK in types:
        return URL_TOKEN
    if FACET_MENTION in types:
        return MENTION_TOKEN
    return None


def apply_facets(text: str, facets) -> tuple[str, int]:
    """
    Replace link and mention facet spans with placeholder tokens. Spans that are out of range,
    overlap an earlier span, or cut a multi-byte character are skipped and counted.

    :param text: str, raw post text
    :param facets: list of dict or None, facets from the post record
    :returns: (str, int), the new text and the number of unusable facets
    """
    if not text or not facets:
        return text or "", 0
    raw = text.encode("utf-8")
    spans, bad = [], 0
    for f in facets:
        if not isinstance(f, dict) or (token := facet_token(f)) is None:
            continue
        idx = f.get("index") or {}
        s, e = idx.get("byteStart"), idx.get("byteEnd")
        if not isinstance(s, int) or not isinstance(e, int) or not 0 <= s < e <= len(raw):
            bad += 1
            continue
        spans.append((s, e, token))

    out, pos = [], 0
    for s, e, token in sorted(spans):
        if s < pos or not _decodes(raw[s:e]):
            bad += 1
            continue
        out += [raw[pos:s], f" {token} ".encode()]
        pos = e
    out.append(raw[pos:])
    return b"".join(out).decode("utf-8", errors="replace"), bad


def _decodes(b: bytes) -> bool:
    """
    Whether a byte slice is valid UTF-8, which means the facet offsets fall on character boundaries.

    :param b: bytes, slice of the encoded text
    :returns: bool, True when it decodes
    """
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def extract_emoji(text: str) -> list[str]:
    """
    Emoji in a text, one entry per visible emoji including skin tone and flag sequences.

    :param text: str, text
    :returns: list of str, emoji in order of appearance
    """
    return [g for g in _GRAPHEME.findall(text) if _EMOJI.search(g)]


def strip_emoji(text: str) -> str:
    """
    Replace every emoji with a space.

    :param text: str, text
    :returns: str, text without emoji
    """
    return "".join(" " if _EMOJI.search(g) else g for g in _GRAPHEME.findall(text))


def display_clean(text: str | None) -> str:
    """
    Readable cleanup for showing a post, keeping case and emoji.

    :param text: str or None, raw post text
    :returns: str, cleaned text, empty when the input is empty
    """
    if not isinstance(text, str) or not text:
        return ""
    t = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _WS.sub(" ", t).strip()


def normalize(text: str | None, facets=None, *, mask_numbers: bool = True, drop_emoji: bool = True) -> dict:
    """
    Normalize one post for similarity. Unicode compatibility folding (NFKC) turns styled letters such as
    bold or full-width characters into plain ones. Emoji are taken out first because the folding would
    turn some of them into punctuation.

    :param text: str or None, raw post text
    :param facets: list of dict or None, facets from the post record
    :param mask_numbers: bool, replace digit runs with 0
    :param drop_emoji: bool, remove emoji from norm_text
    :returns: dict, norm_text, emoji, n_tokens, n_content_tokens not counting placeholders, facet_errors
    """
    if not isinstance(text, str) or not text:
        return dict(EMPTY, emoji=[])
    t, bad = apply_facets(text, facets)
    t = _INVISIBLE.sub("", t)
    emoji = extract_emoji(t)
    if drop_emoji:
        t = strip_emoji(t)
    t = _VARIATION.sub("", unicodedata.normalize("NFKC", t))
    t = _URL.sub(f" {URL_TOKEN} ", t)
    t = _BARE_DOMAIN.sub(f" {URL_TOKEN} ", t)
    t = _MENTION.sub(f" {MENTION_TOKEN} ", t)
    t = _PUNCT.sub(" ", t.casefold())
    if mask_numbers:
        t = _DIGITS.sub("0", t)
    tokens = _WS.sub(" ", t).strip().split()
    return {
        "norm_text": " ".join(tokens),
        "emoji": emoji,
        "n_tokens": len(tokens),
        "n_content_tokens": sum(tok not in PLACEHOLDERS for tok in tokens),
        "facet_errors": bad,
    }


def content_hash(norm_text: str, n_content_tokens: int, min_tokens: int) -> str | None:
    """
    Exact-duplicate key of a normalized text. Very short texts get none so they do not form huge groups.

    :param norm_text: str, normalized text
    :param n_content_tokens: int, words other than placeholders
    :param min_tokens: int, minimum content words for a key
    :returns: str or None, 16 hex characters of the SHA-1 hash
    """
    if n_content_tokens < min_tokens:
        return None
    return hashlib.sha1(norm_text.encode("utf-8")).hexdigest()[:16]
