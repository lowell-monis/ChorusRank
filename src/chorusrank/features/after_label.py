"""
How much activity made after an account's first label evidence reaches the similarity and graph features.

The content and timing features drop every post made at or after an account's first label evidence. The
near-duplicate search and the co-activity graph are built from every post, so a post made after a removal can still
shape the similarity and graph features of the account and of its partners. This counts how often that happens.
"""

from __future__ import annotations

import pandas as pd


def after(df: pd.DataFrame, did_col: str, first: pd.Series) -> pd.Series:
    """
    Whether each record was made at or after its account's first label evidence.

    :param df: DataFrame, records with an account column and ts
    :param did_col: str, name of the account column
    :param first: Series, first label evidence per account, missing for accounts never labelled
    :returns: Series of bool, one per record
    """
    cutoff = df[did_col].map(first)
    return (cutoff.notna() & (df["ts"] >= cutoff)).astype(bool)


def after_label_counts(posts: pd.DataFrame, sim_posts: pd.DataFrame, communities: pd.DataFrame,
                       entities: pd.DataFrame, interactions: pd.DataFrame, first: pd.Series) -> dict:
    """
    Records made at or after the account's first label evidence, overall and in each input of the similarity and
    graph features.

    :param posts: DataFrame, posts with event_id, did, ts
    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param communities: DataFrame, co-activity communities with did
    :param entities: DataFrame, links and tags with did, ts
    :param interactions: DataFrame, interactions with src_did, ts
    :param first: Series, first label evidence per account
    :returns: dict, total and after-label counts per kind of record, with the accounts involved
    """
    late = after(posts, "did", first)
    out = {"posts": {"records": int(len(posts)), "after_label": int(late.sum()),
                     "accounts": int(posts.loc[late, "did"].nunique())}}

    shared = sim_posts.dropna(subset=["nd_cluster"])
    shared = shared[shared.groupby("nd_cluster")["did"].transform("nunique") >= 2]
    shared = shared.merge(posts[["event_id", "ts"]], on="event_id", how="left")
    late_shared = after(shared, "did", first)
    out["posts_in_shared_near_duplicate_clusters"] = {
        "records": int(len(shared)), "after_label": int(late_shared.sum()),
        "accounts": int(shared.loc[late_shared, "did"].nunique()),
        "clusters": int(shared.loc[late_shared, "nd_cluster"].nunique())}

    in_graph = posts[posts["did"].isin(communities["did"])]
    late_graph = after(in_graph, "did", first)
    out["posts_by_co_activity_community_accounts"] = {
        "records": int(len(in_graph)), "after_label": int(late_graph.sum()),
        "accounts": int(in_graph.loc[late_graph, "did"].nunique())}

    late_entities = after(entities, "did", first)
    out["links_and_tags"] = {"records": int(len(entities)), "after_label": int(late_entities.sum())}
    late_interactions = after(interactions, "src_did", first)
    out["interactions"] = {"records": int(len(interactions)), "after_label": int(late_interactions.sum())}
    return out
