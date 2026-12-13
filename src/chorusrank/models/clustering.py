"""
Clustering accounts by their features alone, without any label, and comparing the clusters with the labels
afterwards.

Three methods from the course are used on the same prepared features: k-means, DBSCAN (Ester et al. 1996) and
agglomerative clustering with Ward's linkage. Every setting is chosen without labels. For k-means and agglomerative
clustering the number of clusters is the one with the highest silhouette, the average over accounts of how much
closer an account is to its own cluster than to the nearest other cluster, from -1 to 1. For DBSCAN the radius eps
is read from the knee of the sorted distances to each account's k-th nearest neighbour, the point where the curve
bends most sharply, the usual heuristic of Ester and colleagues.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def prepare(X: pd.DataFrame) -> np.ndarray:
    """
    Features ready for distance-based clustering. Missing values get the median, every feature is mapped to a
    normal shape by its ranks so a few extreme accounts do not dominate the distances, then scaled to unit variance.

    :param X: DataFrame, account features
    :returns: numpy array, prepared features
    """
    pipe = make_pipeline(SimpleImputer(strategy="median"),
                         QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=881),
                         StandardScaler())
    return pipe.fit_transform(X)


def sample_silhouette(Z: np.ndarray, labels: np.ndarray, n: int = 5000, seed: int = 881) -> float:
    """
    Silhouette on a random sample of accounts, since the exact value compares every pair. DBSCAN's noise points
    are left out.

    :param Z: numpy array, prepared features
    :param labels: numpy array, cluster per account, -1 for noise
    :param n: int, accounts in the sample
    :param seed: int, random seed
    :returns: float, silhouette, missing when fewer than two clusters remain
    """
    keep = labels >= 0
    Z, labels = Z[keep], labels[keep]
    if len(np.unique(labels)) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(labels), min(n, len(labels)), replace=False)
    if len(np.unique(labels[idx])) < 2:
        return np.nan
    return float(silhouette_score(Z[idx], labels[idx]))


def choose_kmeans(Z: np.ndarray, ks=range(2, 11), seed: int = 881) -> tuple[np.ndarray, pd.DataFrame]:
    """
    k-means for each k, keeping the k with the highest silhouette, with the within-cluster sum of squares reported
    for an elbow plot.

    :param Z: numpy array, prepared features
    :param ks: iterable of int, numbers of clusters to try
    :param seed: int, random seed
    :returns: (numpy array, DataFrame), clusters of the chosen k, and silhouette and inertia per k
    """
    rows, fits = {}, {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        fits[k] = km.labels_
        rows[k] = {"silhouette": sample_silhouette(Z, km.labels_), "inertia": float(km.inertia_)}
    table = pd.DataFrame(rows).T
    return fits[int(table["silhouette"].idxmax())], table


def knee(values: np.ndarray) -> int:
    """
    Position of the knee of an increasing curve, the point farthest from the straight line joining its ends.

    :param values: numpy array, sorted increasing values
    :returns: int, position of the knee
    """
    x = np.linspace(0, 1, len(values))
    span = values[-1] - values[0]
    y = (values - values[0]) / span if span > 0 else np.zeros(len(values))
    return int(np.argmax(x - y))


def choose_dbscan(Z: np.ndarray, min_samples: int = 10) -> tuple[np.ndarray, dict]:
    """
    DBSCAN with eps read from the knee of the sorted distances to the min_samples-th nearest neighbour.

    :param Z: numpy array, prepared features
    :param min_samples: int, accounts within eps needed for a core point
    :returns: (numpy array, dict), clusters with -1 for noise, and the chosen eps with the sorted distances
    """
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    kth = np.sort(dist[:, -1])
    eps = float(kth[knee(kth)])
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
    return labels, {"eps": eps, "min_samples": min_samples,
                    "kth_distance_quantiles": {q: float(np.quantile(kth, q)) for q in (0.5, 0.9, 0.99)}}


def choose_agglomerative(Z: np.ndarray, ks=range(2, 11), neighbours: int = 10) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Agglomerative clustering with Ward's linkage, merging only accounts that are near neighbours so it scales to
    every account, keeping the number of clusters with the highest silhouette.

    :param Z: numpy array, prepared features
    :param ks: iterable of int, numbers of clusters to try
    :param neighbours: int, neighbours each account may merge with
    :returns: (numpy array, DataFrame), clusters of the chosen number, and silhouette per number
    """
    graph = kneighbors_graph(Z, neighbours, include_self=False)
    rows, fits = {}, {}
    for k in ks:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=graph).fit_predict(Z)
        fits[k] = labels
        rows[k] = {"silhouette": sample_silhouette(Z, labels)}
    table = pd.DataFrame(rows).T
    return fits[int(table["silhouette"].idxmax())], table


def against_label(clusters: np.ndarray, y: pd.Series) -> dict:
    """
    How clusters line up with a yes or no label: the rate and lift of each cluster, and the adjusted Rand index
    and normalised mutual information over accounts whose label is known.

    :param clusters: numpy array, cluster per account, -1 for noise
    :param y: Series, 1, 0 or missing per account, in the same order
    :returns: dict, per-cluster table and agreement measures
    """
    known = y.notna().to_numpy()
    yk = y[known].astype(int).to_numpy()
    base = yk.mean()
    table = (pd.DataFrame({"cluster": clusters[known], "y": yk}).groupby("cluster")["y"]
             .agg(accounts="size", positive="sum", rate="mean"))
    table["lift"] = table["rate"] / base if base > 0 else np.nan
    return {"base_rate": float(base), "accounts_with_known_label": int(known.sum()),
            "adjusted_rand_index": float(adjusted_rand_score(yk, clusters[known])),
            "normalised_mutual_information": float(normalized_mutual_info_score(yk, clusters[known])),
            "clusters": table.reset_index().to_dict(orient="records")}


def against_gold(clusters: pd.Series, gold: pd.Series, probability: pd.Series) -> dict:
    """
    Weighted share of gold accounts judged coordinated in each cluster, and agreement with the gold labels.

    :param clusters: Series, cluster per gold account
    :param gold: Series, True when judged coordinated
    :param probability: Series, inclusion probability of each gold account
    :returns: dict, per-cluster table and agreement measures
    """
    w = 1 / probability
    df = pd.DataFrame({"cluster": clusters, "gold": gold.astype(int), "w": w})
    rows = df.groupby("cluster").apply(lambda g: pd.Series({
        "gold_accounts": len(g), "coordinated": int(g["gold"].sum()),
        "weighted_share": float(np.average(g["gold"], weights=g["w"]))}), include_groups=False)
    base = float(np.average(df["gold"], weights=df["w"]))
    rows["lift"] = rows["weighted_share"] / base if base > 0 else np.nan
    return {"weighted_base_rate": base,
            "adjusted_rand_index": float(adjusted_rand_score(df["gold"], df["cluster"])),
            "normalised_mutual_information": float(normalized_mutual_info_score(df["gold"], df["cluster"])),
            "clusters": rows.reset_index().to_dict(orient="records")}
