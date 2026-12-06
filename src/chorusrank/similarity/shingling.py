"""
Text normalization and shingling for near-duplicate search.

A shingle is a short overlapping piece of a text, either k consecutive characters or k consecutive words.
Two posts are near-duplicates when their sets of shingles overlap heavily, which survives small edits
that exact matching misses.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

PRIME = (1 << 31) - 1

_URL = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|io|ch|me|xyz|co|app|ly|gg)(/\S*)?)", re.I)
_MENTION = re.compile(r"@[\w.-]+")
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")
_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s#]")
_SPACE = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """
    Reduce a post to the form compared for similarity, so that templates differing only in links,
    mentions, numbers, case, or punctuation look the same. Links become url, mentions become mention,
    and every run of digits becomes 0.

    :param text: str or None, raw post text
    :returns: str, normalized text, empty when the input is empty
    """
    if not text:
        return ""
    t = _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text)).casefold()
    t = _URL.sub(" url ", t)
    t = _MENTION.sub(" mention ", t)
    t = _DIGITS.sub("0", t)
    t = _PUNCT.sub(" ", t).replace("_", " ")
    return _SPACE.sub(" ", t).strip()


def char_shingles(text: str, k: int = 5) -> set[str]:
    """
    Split a text into its overlapping k-character pieces. A text shorter than k is one shingle.

    :param text: str, normalized text
    :param k: int, characters per shingle
    :returns: set of str, distinct shingles
    """
    if len(text) <= k:
        return {text} if text else set()
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def word_shingles(text: str, k: int = 3) -> set[str]:
    """
    Split a text into its overlapping k-word pieces. A text with k words or fewer is one shingle.

    :param text: str, normalized text
    :param k: int, words per shingle
    :returns: set of str, distinct shingles
    """
    toks = text.split()
    if len(toks) <= k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


class Shingler:
    """
    Turns texts into sets of shingle ids. Each shingle is hashed with blake2b to an integer below
    PRIME, which keeps ids stable across runs and small enough for MinHash arithmetic. Hashes are
    cached because most shingles repeat across posts.

    :param kind: str, char for character shingles or word for word shingles
    :param k: int, shingle length in characters or words
    """

    def __init__(self, kind: str = "char", k: int = 5):
        if kind not in ("char", "word"):
            raise ValueError("kind must be char or word")
        self.kind, self.k = kind, k
        self._split = char_shingles if kind == "char" else word_shingles
        self._cache: dict[str, int] = {}

    def _hash(self, shingle: str) -> int:
        """
        Hash one shingle, reusing the cached value when seen before.

        :param shingle: str, one shingle
        :returns: int, id below PRIME
        """
        h = self._cache.get(shingle)
        if h is None:
            digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=4).digest()
            h = self._cache[shingle] = int.from_bytes(digest, "little") % PRIME
        return h

    def ids(self, text: str) -> np.ndarray:
        """
        Shingle a normalized text and hash every shingle.

        :param text: str, normalized text
        :returns: numpy uint64 array, sorted distinct shingle ids
        """
        return np.unique(np.fromiter((self._hash(s) for s in self._split(text, self.k)), dtype=np.uint64))

    def ids_many(self, texts) -> list[np.ndarray]:
        """
        Shingle and hash many texts.

        :param texts: iterable of str, normalized texts
        :returns: list of numpy uint64 arrays, one per text
        """
        return [self.ids(t) for t in texts]
