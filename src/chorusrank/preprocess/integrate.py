"""
Join posts, entities, interactions, profiles, and labels into one row per account.
"""

from __future__ import annotations

import pandas as pd

from .util import first_mode, flag, to_utc

PROFILE_FLAGS = ("has_avatar", "has_banner", "is_self_declared_bot", "is_self_labeled")
PROFILE_COUNTS = ("followers_count", "follows_count", "posts_count")
ENTITY_TYPES = ("url", "domain", "hashtag", "mention", "emoji")
UNCOUNTED = ("n_check_days", "n_valid_checks", "n_status_changes")


def handle_map(posts: pd.DataFrame, profiles: pd.DataFrame) -> dict[str, str]:
    """
    Lookup from lowercase handle to DID, from posts and profiles.

    :param posts: DataFrame, posts table with handle and did
    :param profiles: DataFrame, profiles with handle and did
    :returns: dict of str to str, handle to DID
    """
    pairs = pd.concat([posts[["handle", "did"]], profiles[["handle", "did"]]]).dropna().drop_duplicates("handle", keep="last")
    return dict(zip(pairs["handle"].str.lower(), pairs["did"]))


def profile_table(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Profile features, latest enrichment per account.

    :param profiles: DataFrame, raw profiles
    :returns: DataFrame, profile features indexed by did
    """
    p = profiles.assign(enriched_ts=to_utc(profiles["enriched_at"]))
    p = p.sort_values("enriched_ts", kind="stable").drop_duplicates("did", keep="last")
    handle = p["handle"].fillna("").str.lower()
    first_label = handle.str.split(".").str[0]
    out = pd.DataFrame({
        "did": p["did"], "profile_handle": p["handle"], "display_name": p["display_name"],
        "description": p["description"], "account_created_ts": to_utc(p["created_at"]),
        "profile_enriched_ts": p["enriched_ts"], "website": p["raw_profile__website"],
        "joined_via_starter_pack": p["raw_profile__joinedViaStarterPack__uri"],
        "handle_is_default_domain": handle.str.endswith(".bsky.social"),
        "handle_n_digits": first_label.str.count(r"\d"), "handle_len": first_label.str.len(),
        "display_name_len": p["display_name"].fillna("").str.len(),
        "description_len": p["description"].fillna("").str.len(),
    })
    for c in PROFILE_COUNTS:
        out[c] = p[c]
    for c in PROFILE_FLAGS:
        out[c] = flag(p, c)
    return out.set_index("did")


def activity_table(posts: pd.DataFrame, entities: pd.DataFrame, interactions: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """
    Per-account activity counts and summaries.

    :param posts: DataFrame, posts table
    :param entities: DataFrame, entity table
    :param interactions: DataFrame, interaction table
    :param groups: DataFrame, exact-duplicate groups
    :returns: DataFrame, activity features indexed by did
    """
    g = posts.sort_values("ts", kind="stable").groupby("did")
    a = pd.DataFrame({
        "n_events": g.size(), "n_posts": g["is_post"].sum(), "n_reposts": g["is_repost"].sum(),
        "n_replies": g["is_reply"].sum(), "n_quotes": g["is_quote"].sum(), "n_deleted": g["is_deleted"].sum(),
        "n_edited": g["is_edited"].sum(), "n_backdated": g["is_backdated"].sum(), "n_bridged": g["is_bridged"].sum(),
        "first_ts": g["ts"].min(), "last_ts": g["ts"].max(), "n_distinct_content": g["content_hash"].nunique(),
        "mean_content_tokens": g["n_content_tokens"].mean(), "latest_handle": g["handle"].last(),
        "primary_query_tag": g["query_tag"].agg(first_mode),
        "time_slices_active": g["time_slice"].agg(lambda s: sorted(set(s.dropna()))),
        "strata": g["stratum"].agg(lambda s: sorted(set(s.dropna()))),
        "active_days": g["ts"].agg(lambda s: s.dt.date.nunique()),
    })
    a["frac_deleted"] = a["n_deleted"] / a["n_events"]
    if "bucket_300s" in posts:
        a["n_active_buckets_300s"] = g["bucket_300s"].nunique()

    cross = set(groups.loc[groups["cross_account"], "content_hash"])
    a["n_posts_shared_text_cross_account"] = posts["content_hash"].isin(cross).groupby(posts["did"]).sum()

    ent = entities.groupby(["did", "entity_type"]).size().unstack(fill_value=0)
    for t in ENTITY_TYPES:
        a[f"n_{t}_mentions"] = ent[t] if t in ent else 0
    dom = entities.loc[entities["entity_type"] == "domain"].groupby("did")
    a["n_distinct_domains"] = dom["value"].nunique()
    a["n_shortener_links"] = dom["is_shortener"].sum()

    i = interactions.loc[~interactions["is_self"]]
    a["n_interactions_out"] = i.groupby("src_did").size()
    a["n_interactions_in"] = i.groupby("dst_did").size()
    a["n_distinct_targets_out"] = i.groupby("src_did")["dst_did"].nunique()
    return a


def build_accounts(posts, entities, interactions, groups, profiles, labels) -> pd.DataFrame:
    """
    One row per account joining profile, activity, and label columns, with coverage flags.

    :param posts: DataFrame, posts table
    :param entities: DataFrame, entity table
    :param interactions: DataFrame, interaction table
    :param groups: DataFrame, exact-duplicate groups
    :param profiles: DataFrame, raw profiles
    :param labels: DataFrame, fused labels with did
    :returns: DataFrame, accounts table
    """
    prof = profile_table(profiles)
    act = activity_table(posts, entities, interactions, groups)
    lab = labels.set_index("did")
    acc = pd.DataFrame(index=prof.index.union(act.index).union(lab.index).rename("did")).join(prof).join(act).join(lab)
    acc["has_profile"] = acc.index.isin(prof.index)
    acc["has_posts"] = acc.index.isin(act.index)
    acc["has_status_checks"] = acc["n_check_days"].notna()
    acc["handle"] = acc["profile_handle"].fillna(acc["latest_handle"])
    acc["account_age_days_at_first_post"] = (acc["first_ts"] - acc["account_created_ts"]).dt.total_seconds() / 86400
    counts = [c for c in acc.columns if c.startswith("n_") and c not in UNCOUNTED]
    acc[counts] = acc[counts].fillna(0)
    return acc.reset_index()
