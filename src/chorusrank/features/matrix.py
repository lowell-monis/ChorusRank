"""
Assemble the account feature table from every stage's outputs.

Column prefixes name the feature groups, p profile, c content, t timing, s similarity, g graph, so models
can be trained on any combination of groups.
"""

from __future__ import annotations

import pandas as pd

from ..paths import stage_dir
from ..topics import family
from .account import LOG_COLUMNS, before_label, content_features, log_counts, profile_features, timing_features
from .network import campaign_groups, graph_features, similarity_features

GROUPS = {"p": "profile", "c": "content", "t": "timing", "s": "similarity", "g": "graph"}
LABELS = ["y_strict", "y_sustained", "y_coord", "y_broad"]


def group_columns(columns, groups: str) -> list[str]:
    """
    Feature columns belonging to the given groups.

    :param columns: iterable of str, column names
    :param groups: str, group letters such as pct
    :returns: list of str, matching columns
    """
    return [c for c in columns if c[:2] in {f"{g}_" for g in groups}]


def account_context(posts: pd.DataFrame, dids: pd.Index) -> pd.DataFrame:
    """
    Per-account values used to split the evaluation, the main time slice and the main topic family.

    :param posts: DataFrame, posts with did, time_slice, query_tag
    :param dids: Index, accounts
    :returns: DataFrame, time_slice and family indexed by did
    """
    p = posts.assign(family=family(posts["query_tag"]))
    main = lambda s: s.mode().iloc[0] if s.notna().any() else None
    return pd.DataFrame({"time_slice": p.groupby("did")["time_slice"].agg(main),
                         "family": p.groupby("did")["family"].agg(main)}).reindex(dids)


def build(snap: str | None = None, similarity_run: str | None = None, graph_run: str | None = None) -> pd.DataFrame:
    """
    Feature table with one row per posting account, its labels, campaign group, time slice, and family.

    :param snap: str or None, snapshot date, the latest when None
    :param similarity_run: str or None, similarity settings folder, the main setting when None
    :param graph_run: str or None, graph settings folder, the main setting when None
    :returns: DataFrame, features, labels, group, time_slice, family, label_first_ts indexed by did
    """
    pp = stage_dir("clean", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet")
    accounts = accounts[accounts["has_posts"]]
    dids = pd.Index(accounts["did"], name="did")
    first_label = accounts.set_index("did")["label_first_ts"]
    posts = pd.read_parquet(pp / "posts.parquet")
    entities = pd.read_parquet(pp / "post_entities.parquet")
    interactions = pd.read_parquet(pp / "interactions.parquet")
    sim_posts = pd.read_parquet(stage_dir("similarity", snap, similarity_run) / "posts.parquet")
    edges = pd.read_parquet(stage_dir("graph", snap, graph_run) / "edges.parquet")
    communities = pd.read_parquet(stage_dir("graph", snap, graph_run) / "communities.parquet")
    significance = pd.read_parquet(stage_dir("significance", snap, graph_run) / "accounts.parquet")

    early = before_label(posts, first_label)
    parts = [profile_features(accounts), content_features(early, entities, interactions), timing_features(early),
             similarity_features(sim_posts, accounts, significance), graph_features(edges, communities, interactions, dids)]
    X = log_counts(pd.concat([part.reindex(dids) for part in parts], axis=1), LOG_COLUMNS)
    meta = accounts.set_index("did")[LABELS + ["label_first_ts"]]
    # an account labelled before any of its posts keeps no activity, and empty features would mark it as labelled
    meta["no_activity_before_label"] = meta["label_first_ts"].notna() & ~meta.index.isin(early["did"])
    groups = campaign_groups(dids, edges, sim_posts)
    return X.join(meta).join(groups).join(account_context(posts, dids))


def excluded_accounts(snap: str | None = None) -> pd.Index:
    """
    Accounts labelled before any of their posts. Their content and timing features are empty, which reveals the
    label, so every track leaves them out of training, testing and every measurement against a label.

    :param snap: str or None, snapshot date
    :returns: Index, account ids
    """
    clean = stage_dir("clean", snap)
    first = pd.read_parquet(clean / "labels.parquet", columns=["did", "label_first_ts"]).set_index("did")["label_first_ts"]
    early = before_label(pd.read_parquet(clean / "posts.parquet", columns=["did", "ts"]), first)
    return first.index[first.notna() & ~first.index.isin(early["did"])]
