"""
Checks the from-scratch MinHash and LSH against exact Jaccard, brute force, and datasketch.
"""

import random

import numpy as np
import pandas as pd
import pytest
from datasketch import MinHash

from chorusrank.similarity import (
    LSHIndex, MinHasher, Shingler, SimilarityConfig, approx_threshold, char_shingles,
    choose_params, cluster_pairs, estimate_jaccard, jaccard, run, s_curve,
)
from chorusrank.preprocess.text import normalize
from chorusrank.similarity.validate import brute_force_pairs, recall

WORDS = ("wallet recovery support crypto token airdrop claim free giveaway link telegram bonus "
         "urgent seed phrase sync connect fix issue official team").split()


def make_corpus(n_templates=60, copies=6, n_noise=400, seed=0):
    """
    Synthetic posts made of templates copied with a few word swaps, plus random noise posts.

    :param n_templates: int, number of templates
    :param copies: int, edited copies per template
    :param n_noise: int, unrelated random posts
    :param seed: int, random seed
    :returns: list of str, posts
    """
    rng = random.Random(seed)
    texts = []
    for _ in range(n_templates):
        base = [rng.choice(WORDS) for _ in range(rng.randint(10, 20))]
        for _ in range(copies):
            t = base[:]
            for _ in range(rng.randint(0, 2)):
                t[rng.randrange(len(t))] = rng.choice(WORDS)
            texts.append(" ".join(t))
    texts += [" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 20))) for _ in range(n_noise)]
    return texts


def norm(text):
    return normalize(text)["norm_text"]


def posts_frame(texts):
    out = pd.DataFrame([normalize(t) for t in texts])
    return out.assign(event_id=range(len(texts)))


def test_normalize_masks_noise():
    a = norm("Claim 500 $ETH now at https://scam.xyz/abc @bob.bsky.social!!")
    b = norm("claim 750 $eth NOW at https://other.io @alice.bsky.social")
    assert a == b


def test_minhash_identical_and_disjoint():
    sh, mh = Shingler(), MinHasher(128)
    x = mh.signature(sh.ids("the quick brown fox jumps"))
    y = mh.signature(sh.ids("zzzzzzzzzzqqqqqqqqqq"))
    assert estimate_jaccard(x, x) == 1.0
    assert estimate_jaccard(x, y) < 0.05


def test_chunked_signatures_match_single():
    sh, mh = Shingler(), MinHasher(64)
    ids = sh.ids_many(make_corpus(5, 3, 20))
    sig = mh.signatures(ids, chunk=200)
    for i, x in enumerate(ids):
        assert np.array_equal(sig[i], mh.signature(x))


def test_estimate_error_within_theory_and_close_to_datasketch():
    texts = make_corpus(30, 4, 50, seed=1)
    sh, mh = Shingler(), MinHasher(128)
    shingles = [char_shingles(t) for t in texts]
    sig = mh.signatures(sh.ids_many(texts))
    rng = random.Random(2)
    ours, theirs = [], []
    for _ in range(400):
        i, j = rng.randrange(len(texts)), rng.randrange(len(texts))
        true = jaccard(shingles[i], shingles[j])
        ours.append(abs(estimate_jaccard(sig[i], sig[j]) - true))
        a, b = MinHash(num_perm=128, seed=1), MinHash(num_perm=128, seed=1)
        a.update_batch([s.encode() for s in shingles[i]])
        b.update_batch([s.encode() for s in shingles[j]])
        theirs.append(abs(a.jaccard(b) - true))
    assert np.mean(ours) < np.sqrt(0.25 / 128)
    assert np.mean(ours) < np.mean(theirs) + 0.01


def test_s_curve_and_params():
    assert s_curve(1.0, 16, 8) == pytest.approx(1.0)
    assert s_curve(0.0, 16, 8) == pytest.approx(0.0)
    assert approx_threshold(16, 8) == pytest.approx(0.707, abs=0.01)
    bands, rows = choose_params(0.6, 128)
    assert bands * rows == 128
    assert approx_threshold(bands, rows) < 0.6
    assert s_curve(0.6, bands, rows) > 0.95


def test_lsh_recall_against_brute_force():
    texts = [norm(t) for t in make_corpus(80, 5, 600, seed=3)]
    ids = Shingler().ids_many(texts)
    sets = [set(x.tolist()) for x in ids]
    sig = MinHasher(128).signatures(ids)
    cand = LSHIndex(*choose_params(0.6, 128), max_bucket=10_000).candidate_pairs(sig)
    truth = brute_force_pairs(sets, 0.6)
    n = len(texts)
    assert len(truth) > 100
    assert recall(cand, truth) >= 0.95
    assert len(cand) < 0.2 * n * (n - 1) / 2


def test_union_find_components():
    labels = cluster_pairs(6, [(0, 1), (1, 2), (4, 5)])
    assert labels[0] == labels[1] == labels[2]
    assert labels[4] == labels[5]
    assert len(set(labels)) == 3


def test_pipeline_groups_templates():
    texts = make_corpus(10, 4, 30, seed=4)
    res = run(posts_frame(texts), SimilarityConfig(threshold=0.6))
    assert (res.posts.groupby("nd_cluster").size() >= 4).sum() >= 8
    assert res.stats["verified_pairs"] <= res.stats["candidate_pairs"]
