"""
Per-account features from other accounts. Similarity features (prefix s) describe how much an account's
text is copied with other accounts. Graph features (prefix g) describe its place in the co-activity graph
and in the reply, quote, repost, and mention network.

Also builds campaign groups, used to keep accounts that act together on the same side of every
train and test split.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from ..similarity.clusters import cluster_pairs


def similarity_features(sim_posts: pd.DataFrame, accounts: pd.DataFrame, significance: pd.DataFrame) -> pd.DataFrame:
    """
    Near-duplicate features. A shared cluster is a near-duplicate cluster with posts from two or more
    accounts. Cluster p and q come from the timing permutation test, which uses no labels.

    :param sim_posts: DataFrame, similarity output with event_id, did, nd_cluster
    :param accounts: DataFrame, accounts table with did, n_posts, n_posts_shared_text_cross_account
    :param significance: DataFrame, did, nd_min_p, nd_min_q, baseline_flag
    :returns: DataFrame, s_ columns indexed by did
    """
    p = sim_posts[["did", "nd_cluster"]]
    accounts_in = p.groupby("nd_cluster")["did"].nunique()
    p = p.assign(cluster_accounts=p["nd_cluster"].map(accounts_in))
    own_copies = p.groupby(["did", "nd_cluster"])["nd_cluster"].transform("size")
    g = p.groupby("did")
    out = pd.DataFrame({
        "s_shared_post_share": g["cluster_accounts"].agg(lambda s: (s >= 2).mean()),
        "s_max_cluster_accounts": g["cluster_accounts"].max(),
        "s_self_copy_share": (own_copies >= 2).groupby(p["did"]).mean(),
    })
    shared = p[p["cluster_accounts"] >= 2][["did", "nd_cluster"]].drop_duplicates()
    pairs = shared.merge(shared, on="nd_cluster")
    out["s_copy_partners"] = pairs[pairs["did_x"] != pairs["did_y"]].groupby("did_x")["did_y"].nunique()
    a = accounts.set_index("did")
    out = out.reindex(a.index)
    out["s_exact_copy_share"] = a["n_posts_shared_text_cross_account"] / a["n_posts"].replace(0, np.nan)
    sig = significance.set_index("did")
    out["s_min_cluster_p"] = sig["nd_min_p"]
    out["s_min_cluster_q"] = sig["nd_min_q"]
    out["s_sync_rule"] = sig["baseline_flag"].astype(float)
    zero = ["s_shared_post_share", "s_max_cluster_accounts", "s_self_copy_share", "s_copy_partners", "s_sync_rule"]
    out[zero] = out[zero].fillna(0)
    out[["s_min_cluster_p", "s_min_cluster_q"]] = out[["s_min_cluster_p", "s_min_cluster_q"]].fillna(1.0)
    return out


def graph_features(edges: pd.DataFrame, communities: pd.DataFrame, interactions: pd.DataFrame,
                   dids: pd.Index) -> pd.DataFrame:
    """
    Graph features. Accounts outside the co-activity graph get 0 and g_in_graph 0.

    Weighted degree is the sum of edge weights. Clustering is the share of an account's neighbour pairs
    that are also linked. PageRank is the long-run share of time a random walk spends on the account.
    Community density is the share of possible member pairs that are linked. Reciprocity is the share of
    accounts it replied to, quoted, reposted, or mentioned that did the same to it.

    :param edges: DataFrame, co-activity edges with a, b, weight
    :param communities: DataFrame, did, community, community_size
    :param interactions: DataFrame, interactions with src_did, dst_did, is_self
    :param dids: Index, accounts to describe
    :returns: DataFrame, g_ columns indexed by did
    """
    G = nx.Graph()
    G.add_weighted_edges_from(zip(edges["a"], edges["b"], edges["weight"]))
    out = pd.DataFrame(index=dids)
    out["g_in_graph"] = out.index.isin(list(G.nodes)).astype(float)
    out["g_degree"] = pd.Series(dict(G.degree()))
    out["g_weighted_degree"] = pd.Series(dict(G.degree(weight="weight")))
    # networkx sums in a different order each run so the last digits are rounded away
    out["g_clustering"] = pd.Series(nx.clustering(G, weight="weight")).round(12)
    out["g_pagerank"] = (pd.Series(nx.pagerank(G, weight="weight")) * G.number_of_nodes()).round(12)

    comm = communities.set_index("did")
    out["g_community_size"] = comm["community_size"]
    links = edges.assign(ca=edges["a"].map(comm["community"]), cb=edges["b"].map(comm["community"]))
    inside = links[links["ca"] == links["cb"]].groupby("ca").size()
    size = comm.groupby("community")["community_size"].first()
    density = inside / (size * (size - 1) / 2)
    out["g_community_density"] = comm["community"].map(density)

    i = interactions[~interactions["is_self"]][["src_did", "dst_did"]].drop_duplicates()
    back = i.merge(i, left_on=["src_did", "dst_did"], right_on=["dst_did", "src_did"])
    out["g_targets_out"] = i.groupby("src_did").size()
    out["g_targeted_in"] = i.groupby("dst_did").size()
    out["g_reciprocity"] = back.groupby("src_did_x").size() / out["g_targets_out"]
    return out.fillna(0)


def campaign_groups(dids: pd.Index, edges: pd.DataFrame, sim_posts: pd.DataFrame) -> pd.Series:
    """
    Group id per account. Accounts linked in the co-activity graph or sharing a near-duplicate cluster at any
    time get the same group, and the groups are the connected pieces. Splitting by group keeps a campaign
    from having members in both the training and the test data.

    :param dids: Index, accounts
    :param edges: DataFrame, co-activity edges with a, b
    :param sim_posts: DataFrame, similarity output with did, nd_cluster
    :returns: Series, group id per account
    """
    idx = pd.Series(np.arange(len(dids)), index=dids)
    pairs = list(zip(edges["a"].map(idx), edges["b"].map(idx)))
    first = sim_posts.drop_duplicates(["nd_cluster", "did"]).assign(i=lambda d: d["did"].map(idx)).dropna(subset=["i"])
    anchor = first.groupby("nd_cluster")["i"].transform("first")
    pairs += list(zip(anchor.astype(int), first["i"].astype(int)))
    pairs = [(a, b) for a, b in pairs if not (pd.isna(a) or pd.isna(b)) and a != b]
    return pd.Series(cluster_pairs(len(dids), pairs), index=dids, name="group")
