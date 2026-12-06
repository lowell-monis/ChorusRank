"""
From-scratch MinHash and LSH near-duplicate search. Only numpy and the standard library are used
outside validate.py.
"""

from .clusters import UnionFind, cluster_pairs
from .lsh import LSHIndex, approx_threshold, choose_params, s_curve, verify_pairs
from .minhash import MinHasher, estimate_jaccard, jaccard
from .pipeline import SimilarityConfig, SimilarityResult, prepare_texts, run
from .shingling import Shingler, char_shingles, normalize, word_shingles
