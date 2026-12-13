import numpy as np
import pandas as pd

from chorusrank.models.clustering import against_gold, against_label, choose_dbscan, choose_kmeans, knee


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [8, 0], [0, 8]])
    Z = np.vstack([c + rng.normal(0, 0.5, (200, 2)) for c in centres])
    return Z, np.repeat([0, 1, 2], 200)


def test_kmeans_finds_three_blobs_without_labels():
    Z, truth = blobs()
    labels, table = choose_kmeans(Z, ks=range(2, 6))
    assert len(set(labels)) == 3 and table["silhouette"].idxmax() == 3


def test_dbscan_eps_from_the_knee_separates_blobs():
    Z, truth = blobs()
    labels, settings = choose_dbscan(Z, min_samples=5)
    assert len(set(labels) - {-1}) == 3 and settings["eps"] > 0


def test_knee_of_a_bent_curve():
    values = np.concatenate([np.linspace(0, 1, 90), np.linspace(1, 20, 10)])
    assert 85 <= knee(values) <= 92


def test_label_comparison_ignores_unknown_and_scores_perfect_agreement():
    clusters = np.array([0, 0, 1, 1, 1])
    y = pd.Series([0, 0, 1, 1, np.nan])
    r = against_label(clusters, y)
    assert r["accounts_with_known_label"] == 4 and r["adjusted_rand_index"] == 1.0
    assert r["clusters"][1]["lift"] == 2.0


def test_gold_comparison_is_weighted():
    clusters = pd.Series([0, 0, 1, 1])
    gold = pd.Series([False, False, True, False])
    probability = pd.Series([1.0, 1.0, 1.0, 0.5])
    r = against_gold(clusters, gold, probability)
    assert abs(r["clusters"][1]["weighted_share"] - 1 / 3) < 1e-9
