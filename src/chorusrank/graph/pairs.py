"""
Pair credibility model, the second part of ChorusRank after SybilHunter (Mao et al. 2022).

Each co-activity link joins two accounts that posted the same thing at nearly the same time. Some links are
real partners in a campaign and some are coincidences, such as two people sharing the same news story. The
pair model is a classifier over links that predicts whether the two accounts have the same label, both
removed or both normal. Its probability becomes the link's weight in propagation, so links between
accounts that look alike count more and coincidental links count less.

Pair features are the link's own evidence (shared near-duplicate texts, links, and targets, with their rarity
weights) and how far apart the two accounts are on a few profile and behaviour features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from chorusrank.models import grouped_folds, make_classifier, positive_score
from chorusrank.models.detectors import CLASSIFIERS, settings
from chorusrank.models.metrics import summary

EDGE_COLUMNS = ["n_nd", "w_nd", "n_link", "w_link", "n_target", "w_target", "coactions", "weight"]
ACCOUNT_COLUMNS = ["p_age_days_at_first_post", "p_followers", "p_follows", "p_profile_posts", "p_handle_len",
                   "c_urls_per_post", "c_telegram_rate", "s_self_copy_share", "t_records", "t_hour_entropy"]
LOG_COLUMNS = {"p_age_days_at_first_post", "p_followers", "p_follows", "p_profile_posts", "t_records"}


def pair_features(edges: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """
    Features of each link, the link's own evidence plus the gap between its two accounts.

    :param edges: DataFrame, co-activity edges with a, b and the edge columns
    :param features: DataFrame, account features indexed by did
    :returns: DataFrame, one row per edge
    """
    X = edges[EDGE_COLUMNS].astype(float).copy()
    for c in ACCOUNT_COLUMNS:
        a, b = features[c].reindex(edges["a"]).to_numpy(float), features[c].reindex(edges["b"]).to_numpy(float)
        if c in LOG_COLUMNS:
            a, b = np.log1p(np.clip(a, 0, None)), np.log1p(np.clip(b, 0, None))
        X[f"gap_{c}"] = np.abs(a - b)
        X[f"min_{c}"] = np.fmin(a, b)
    return X


def pair_labels(edges: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    1 when both accounts carry the same label, 0 when one is removed and the other normal, missing when
    either label is unknown.

    :param edges: DataFrame, edges with a, b
    :param y: Series, 0 or 1 per account indexed by did
    :returns: Series, label per edge
    """
    ya, yb = edges["a"].map(y), edges["b"].map(y)
    return (ya == yb).astype(float).where(ya.notna() & yb.notna())


def fit_pair_model(X: pd.DataFrame, same: np.ndarray, groups: np.ndarray, name: str = "logistic",
                   k: int = 5) -> tuple[dict, np.ndarray, dict]:
    """
    Choose the model setting by grouped cross-validation on training links and return out-of-fold scores.
    The rare class is a link between a removed and a normal account, so settings are compared on how well
    one minus the score ranks those links.

    :param X: DataFrame, pair features of training links
    :param same: numpy array, 1 for same label, 0 for different
    :param groups: numpy array, campaign group of each link
    :param name: str, classifier name
    :param k: int, folds
    :returns: (dict, numpy array, dict), chosen setting, out-of-fold probability of same label, and the
        cross-validated average precision of each setting for finding different-label links
    """
    folds = grouped_folds(1 - same, groups, k)
    fits = {}
    for params in settings(CLASSIFIERS[name][1]):
        oof = np.zeros(len(same))
        for tr, va in folds:
            oof[va] = positive_score(make_classifier(name, params).fit(X.iloc[tr], same[tr]), X.iloc[va])
        fits[str(params)] = (params, oof, summary(1 - same, 1 - oof)["average_precision"])
    best = max(fits, key=lambda p: fits[p][2])
    return fits[best][0], fits[best][1], {p: v[2] for p, v in fits.items()}


def pair_scores(edges: pd.DataFrame, features: pd.DataFrame, y: pd.Series, train: pd.Series,
                groups: pd.Series, name: str = "logistic") -> tuple[pd.DataFrame, dict]:
    """
    A same-label probability for every link. Links between training accounts get out-of-fold scores, and
    all other links are scored by the model refitted on every labelled training link, so no link is scored
    by a model that saw its own label.

    :param edges: DataFrame, co-activity edges
    :param features: DataFrame, account features indexed by did
    :param y: Series, 0 or 1 per account, missing when unknown
    :param train: Series, True for training accounts, indexed by did
    :param groups: Series, campaign group per account
    :param name: str, classifier name
    :returns: (DataFrame, dict), a, b, pair_score, same_label, scored_by per link, and a report
    """
    X = pair_features(edges, features)
    same = pair_labels(edges, y)
    in_train = (edges["a"].map(train).fillna(False) & edges["b"].map(train).fillna(False)).to_numpy(bool)
    fit_rows = in_train & same.notna().to_numpy()
    s = same[fit_rows].to_numpy(int)
    params, oof, by_setting = fit_pair_model(X[fit_rows], s, edges["a"].map(groups)[fit_rows].to_numpy(), name)
    model = make_classifier(name, params).fit(X[fit_rows], s)
    score = positive_score(model, X)
    score[fit_rows] = oof
    out = edges[["a", "b"]].assign(pair_score=score, same_label=same.to_numpy(),
                                   scored_by=np.where(fit_rows, "out_of_fold", "refit_on_training_links"))
    held = ~in_train & same.notna().to_numpy()
    report = {"model": name, "setting": params, "cv_average_precision_by_setting": by_setting,
              "training_links": int(fit_rows.sum()), "training_different_label_links": int((s == 0).sum()),
              "cv_finding_different_label_links": summary(1 - s, 1 - oof),
              "held_out_links": int(held.sum()), "held_out_different_label_links": int((same[held] == 0).sum())}
    if (same[held] == 0).any():
        report["held_out_finding_different_label_links"] = summary(
            1 - same[held].to_numpy(int), 1 - score[held])
    return out, report


def cluster_pairs(members: dict, coordinated: dict) -> pd.DataFrame:
    """
    Every pair of accounts inside each hand-labelled cluster, labelled 1 when the cluster was settled as
    coordinated and 0 when not. A pair seen in two clusters keeps the first.

    :param members: dict, cluster item to the set of its accounts
    :param coordinated: dict, cluster item to True or False
    :returns: DataFrame, a, b, cluster, coordinated
    """
    rows = [(a, b, item, int(coordinated[item])) for item, dids in members.items() if item in coordinated
            for i, a in enumerate(sorted(dids)) for b in sorted(dids)[i + 1:]]
    return pd.DataFrame(rows, columns=["a", "b", "cluster", "coordinated"]).drop_duplicates(["a", "b"])


def with_edge_evidence(pairs: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """
    Add the co-activity evidence of each pair, zero for pairs that never acted within the time window.

    :param pairs: DataFrame, needs a, b with a before b
    :param edges: DataFrame, co-activity edges
    :returns: DataFrame, pairs with the edge columns
    """
    return pairs.merge(edges[["a", "b"] + EDGE_COLUMNS], on=["a", "b"], how="left").fillna(
        {c: 0 for c in EDGE_COLUMNS})


def leave_one_cluster_out(X: pd.DataFrame, y: np.ndarray, clusters: np.ndarray, name: str = "logistic",
                          params: dict | None = None) -> np.ndarray:
    """
    Score each pair with a model trained on every other cluster, so no pair is scored by a model that saw
    its own cluster. The setting is fixed in advance, since there are too few clusters to tune it.

    :param X: DataFrame, pair features
    :param y: numpy array, 1 for pairs in coordinated clusters
    :param clusters: numpy array, cluster of each pair
    :param name: str, classifier name
    :param params: dict, settings, the strongest regularization in the grid when omitted
    :returns: numpy array, held-out probability of coordination per pair
    """
    params = params or {"C": 0.01}
    out = np.full(len(y), np.nan)
    for c in np.unique(clusters):
        held = clusters == c
        if len(np.unique(y[~held])) < 2:
            continue
        model = make_classifier(name, params).fit(X[~held], y[~held])
        out[held] = positive_score(model, X[held])
    return out


def attach_pair_scores(edges: pd.DataFrame, run) -> pd.DataFrame:
    """
    Add the saved pair scores of a model run to the edges, the removal-trained pair_score and the
    gold-trained gold_pair_score, whichever exist.

    :param edges: DataFrame, co-activity edges
    :param run: Path, model run folder
    :returns: DataFrame, edges with the available score columns
    """
    for file, column in (("pair_scores.parquet", "pair_score"), ("gold_pair_scores.parquet", "gold_pair_score")):
        if (run / file).exists():
            edges = edges.merge(pd.read_parquet(run / file)[["a", "b", column]], on=["a", "b"], how="left")
    return edges


def link_labels(edges: pd.DataFrame, accounts: pd.Series, clusters: dict) -> pd.Series:
    """
    Gold labels for co-activity links. A link is 1 when both accounts were judged coordinated, or both belong
    to a cluster judged coordinated. It is 0 when both belong to a cluster judged not coordinated, or one
    account was judged coordinated and the other not. Links with no gold information stay missing. When the
    rules disagree for one link, the link stays missing.

    :param edges: DataFrame, co-activity links with a and b
    :param accounts: Series, 1 or 0 per gold account indexed by did
    :param clusters: dict, cluster item to (set of member accounts, True when judged coordinated)
    :returns: Series, 1, 0 or missing per link
    """
    a, b = edges["a"].map(accounts), edges["b"].map(accounts)
    positive = (a == 1) & (b == 1)
    negative = a.notna() & b.notna() & (a != b)
    for members, coordinated in clusters.values():
        both = edges["a"].isin(members) & edges["b"].isin(members)
        if coordinated:
            positive |= both
        else:
            negative |= both
    out = pd.Series(np.nan, index=edges.index)
    out[positive & ~negative] = 1.0
    out[negative & ~positive] = 0.0
    return out


def link_components(edges: pd.DataFrame) -> pd.Series:
    """
    Connected component of each link in the co-activity graph, so held-out links never share an account with
    training links.

    :param edges: DataFrame, links with a and b
    :returns: Series, component number per link
    """
    import networkx as nx

    graph = nx.from_pandas_edgelist(edges, "a", "b")
    component = {node: i for i, nodes in enumerate(nx.connected_components(graph)) for node in nodes}
    return edges["a"].map(component)


def held_out_link_scores(X: pd.DataFrame, y: np.ndarray, components: np.ndarray, k: int = 5,
                         params: dict | None = None) -> np.ndarray:
    """
    Score each labelled link with a pair model trained on links of other components only.

    :param X: DataFrame, link features
    :param y: numpy array, 1 or 0 per labelled link
    :param components: numpy array, component of each link
    :param k: int, folds over components, fewer when there are fewer components
    :param params: dict, logistic regression settings, strong regularization when omitted
    :returns: numpy array, held-out probability per link, missing where a training fold had one class
    """
    from sklearn.model_selection import GroupKFold

    params = params or {"C": 0.01}
    out = np.full(len(y), np.nan)
    k = min(k, len(np.unique(components)))
    for fit_idx, held_idx in GroupKFold(n_splits=k).split(X, y, components):
        if len(np.unique(y[fit_idx])) < 2:
            continue
        model = make_classifier("logistic", params).fit(X.iloc[fit_idx], y[fit_idx])
        out[held_idx] = positive_score(model, X.iloc[held_idx])
    return out
