"""
End-to-end near-duplicate detection on posts.

Posts arrive normalized by chorusrank.preprocess, identical normalized texts are collapsed, the distinct texts are shingled,
MinHashed, and banded with LSH, candidates are verified with exact Jaccard, and verified pairs are
joined into clusters with union-find.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .clusters import cluster_pairs
from .lsh import LSHIndex, approx_threshold, choose_params, verify_pairs
from .minhash import MinHasher
from .shingling import Shingler


@dataclass
class SimilarityConfig:
    """
    Settings for one near-duplicate run.

    :param shingle: str, char or word shingles
    :param k: int, shingle length in characters or words
    :param num_perm: int, MinHash signature length
    :param threshold: float, minimum Jaccard for a verified pair
    :param bands: int or None, LSH bands, chosen from the threshold when None
    :param rows: int or None, LSH rows per band, chosen with bands
    :param min_tokens: int, posts with fewer content words are dropped
    :param max_bucket: int, larger LSH buckets are skipped
    :param seed: int, MinHash seed
    """

    shingle: str = "char"
    k: int = 5
    num_perm: int = 128
    threshold: float = 0.6
    bands: int | None = None
    rows: int | None = None
    min_tokens: int = 4
    max_bucket: int = 500
    seed: int = 881

    def band_layout(self) -> tuple[int, int]:
        """
        Bands and rows, taken from the config or chosen from the threshold.

        :returns: (int, int), bands and rows
        """
        if self.bands and self.rows:
            return self.bands, self.rows
        return choose_params(self.threshold, self.num_perm)


@dataclass
class SimilarityResult:
    """
    Output of one run.

    :param posts: DataFrame, one row per kept post with event_id, norm, text_id, nd_cluster
    :param texts: DataFrame, one row per distinct normalized text with text_id, norm, n_posts, nd_cluster
    :param pairs: DataFrame, verified pairs with text_i, text_j, jaccard
    :param signatures: numpy uint32 array, MinHash signature per distinct text
    :param shingle_sets: list of set, shingle ids per distinct text
    :param stats: dict, counts, timings, and settings for the report
    """

    posts: pd.DataFrame
    texts: pd.DataFrame
    pairs: pd.DataFrame
    signatures: np.ndarray
    shingle_sets: list = field(repr=False)
    stats: dict = field(default_factory=dict)


def prepare_texts(posts: pd.DataFrame, min_tokens: int) -> tuple[pd.DataFrame, pd.Series]:
    """
    Drop short posts and give identical normalized texts one shared text_id.

    :param posts: DataFrame, needs event_id, norm_text, n_content_tokens from chorusrank.preprocess
    :param min_tokens: int, minimum content words to keep a post
    :returns: (DataFrame, Series), kept posts with norm and text_id, and the distinct texts indexed by text_id
    """
    df = posts.loc[posts["n_content_tokens"] >= min_tokens, ["event_id", "norm_text"]].rename(columns={"norm_text": "norm"})
    df = df.reset_index(drop=True)
    df["text_id"], uniq = pd.factorize(df["norm"])
    return df, pd.Series(uniq)


def summarize(posts: pd.DataFrame, texts: pd.DataFrame, n_candidates: int, n_skipped: int) -> dict:
    """
    Counts comparing exact matching with LSH clusters.

    :param posts: DataFrame, result posts
    :param texts: DataFrame, result texts
    :param n_candidates: int, LSH candidate pairs
    :param n_skipped: int, LSH buckets skipped as too large
    :returns: dict, counts for the report
    """
    n = len(texts)
    exact = texts.n_posts
    nd = posts.groupby("nd_cluster").agg(posts=("event_id", "size"), texts=("text_id", "nunique"))
    multi = nd[nd.posts >= 2]
    return {
        "posts_kept": len(posts),
        "unique_texts": n,
        "all_pairs": n * (n - 1) // 2,
        "candidate_pairs": n_candidates,
        "skipped_buckets": n_skipped,
        "exact_groups": int((exact >= 2).sum()),
        "posts_in_exact_groups": int(exact[exact >= 2].sum()),
        "nd_clusters": len(multi),
        "posts_in_nd_clusters": int(multi.posts.sum()),
        "nd_clusters_merging_several_texts": int((multi.texts >= 2).sum()),
        "nd_clusters_invisible_to_exact": int((multi.posts == multi.texts).sum()),
    }


def run(posts: pd.DataFrame, cfg: SimilarityConfig | None = None) -> SimilarityResult:
    """
    Find near-duplicate clusters among posts.

    :param posts: DataFrame, needs event_id, norm_text, n_content_tokens
    :param cfg: SimilarityConfig or None, defaults when None
    :returns: SimilarityResult, clusters, pairs, signatures, and stats
    """
    cfg = cfg or SimilarityConfig()
    bands, rows = cfg.band_layout()
    timer = _Timer()

    df, uniq = prepare_texts(posts, cfg.min_tokens)
    ids = Shingler(cfg.shingle, cfg.k).ids_many(uniq)
    sets = [set(x.tolist()) for x in ids]
    timer.lap("shingle")

    sig = MinHasher(cfg.num_perm, cfg.seed).signatures(ids)
    timer.lap("minhash")

    index = LSHIndex(bands, rows, cfg.max_bucket)
    candidates = index.candidate_pairs(sig)
    timer.lap("lsh")

    verified = verify_pairs(candidates, sets, cfg.threshold)
    labels = cluster_pairs(len(uniq), verified)
    timer.lap("verify_cluster")

    texts = pd.DataFrame({"text_id": np.arange(len(uniq)), "norm": uniq.values, "nd_cluster": labels})
    texts["n_posts"] = np.bincount(df["text_id"], minlength=len(uniq))
    df["nd_cluster"] = labels[df["text_id"].values]
    pairs = pd.DataFrame(verified, columns=["text_i", "text_j", "jaccard"])

    stats = {
        "config": asdict(cfg) | {"bands": bands, "rows": rows, "approx_threshold": approx_threshold(bands, rows)},
        "posts_in": len(posts),
        "verified_pairs": len(verified),
        **summarize(df, texts, len(candidates), len(index.skipped_buckets)),
        "seconds": timer.laps,
    }
    return SimilarityResult(df, texts, pairs, sig, sets, stats)


class _Timer:
    """Records elapsed seconds between named steps."""

    def __init__(self):
        self.laps: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        """
        Store the time since the previous lap under a name.

        :param name: str, step name
        """
        now = time.perf_counter()
        self.laps[name] = round(now - self._last, 3)
        self._last = now
