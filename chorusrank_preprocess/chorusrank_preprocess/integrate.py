"""Join posts, entities, interactions, profiles and labels into one row per account."""
from __future__ import annotations

import pandas as pd


def handle_map(posts: pd.DataFrame, profiles: pd.DataFrame) -> dict[str, str]:
    pairs = pd.concat([
        posts[["handle", "did"]], profiles[["handle", "did"]],
    ]).dropna().drop_duplicates("handle", keep="last")
    return dict(zip(pairs["handle"].str.lower(), pairs["did"]))


def profile_table(profiles: pd.DataFrame) -> pd.DataFrame:
    p = profiles.copy()
    p["enriched_ts"] = pd.to_datetime(p["enriched_at"], utc=True, errors="coerce", format="ISO8601")
    p = p.sort_values("enriched_ts", kind="stable").drop_duplicates("did", keep="last")
    out = pd.DataFrame({"did": p["did"]})
    out["profile_handle"] = p["handle"]
    out["display_name"] = p["display_name"]
    out["description"] = p["description"]
    out["account_created_ts"] = pd.to_datetime(p["created_at"], utc=True, errors="coerce",
                                               format="ISO8601")
    out["profile_enriched_ts"] = p["enriched_ts"]
    for c in ("followers_count", "follows_count", "posts_count"):
        out[c] = p[c]
    for c in ("has_avatar", "has_banner", "is_self_declared_bot", "is_self_labeled"):
        out[c] = p[c].fillna(False).astype(bool)
    out["website"] = p["raw_profile__website"]
    out["joined_via_starter_pack"] = p["raw_profile__joinedViaStarterPack__uri"]
    h = p["handle"].fillna("").str.lower()
    out["handle_is_default_domain"] = h.str.endswith(".bsky.social")
    out["handle_n_digits"] = h.str.split(".").str[0].str.count(r"\d")
    out["handle_len"] = h.str.split(".").str[0].str.len()
    out["display_name_len"] = p["display_name"].fillna("").str.len()
    out["description_len"] = p["description"].fillna("").str.len()
    return out.set_index("did")


def activity_table(posts: pd.DataFrame, entities: pd.DataFrame,
                   interactions: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    g = posts.groupby("did")
    a = pd.DataFrame({
        "n_events": g.size(),
        "n_posts": g["is_post"].sum(),
        "n_reposts": g["is_repost"].sum(),
        "n_replies": g["is_reply"].sum(),
        "n_quotes": g["is_quote"].sum(),
        "n_deleted": g["is_deleted"].sum(),
        "n_edited": g["is_edited"].sum(),
        "n_backdated": g["is_backdated"].sum(),
        "n_bridged": g["is_bridged"].sum(),
        "first_ts": g["ts"].min(),
        "last_ts": g["ts"].max(),
        "n_distinct_content": g["content_hash"].nunique(),
        "mean_content_tokens": g["n_content_tokens"].mean(),
        "latest_handle": g["handle"].last(),
        "primary_query_tag": g["query_tag"].agg(
            lambda s: s.mode().iloc[0] if not s.mode().empty else None),
        "time_slices_active": g["time_slice"].agg(lambda s: sorted(set(s.dropna()))),
        "strata": g["stratum"].agg(lambda s: sorted(set(s.dropna()))),
    })
    a["frac_deleted"] = a["n_deleted"] / a["n_events"]
    a["active_days"] = g["ts"].agg(lambda s: s.dt.date.nunique())
    if "bucket_300s" in posts:
        a["n_active_buckets_300s"] = g["bucket_300s"].nunique()

    cross = set(groups.loc[groups["cross_account"], "content_hash"])
    posts_cross = posts["content_hash"].isin(cross)
    a["n_posts_shared_text_cross_account"] = posts_cross.groupby(posts["did"]).sum()

    ent = entities.groupby(["did", "entity_type"]).size().unstack(fill_value=0)
    for t in ("url", "domain", "hashtag", "mention", "emoji"):
        a[f"n_{t}_mentions"] = ent[t] if t in ent else 0
    dom = entities.loc[entities["entity_type"] == "domain"]
    a["n_distinct_domains"] = dom.groupby("did")["value"].nunique()
    a["n_shortener_links"] = dom.groupby("did")["is_shortener"].sum()

    i = interactions.loc[~interactions["is_self"]]
    a["n_interactions_out"] = i.groupby("src_did").size()
    a["n_interactions_in"] = i.groupby("dst_did").size()
    a["n_distinct_targets_out"] = i.groupby("src_did")["dst_did"].nunique()
    return a


def build_accounts(posts, entities, interactions, groups, profiles, labels) -> pd.DataFrame:
    prof = profile_table(profiles)
    act = activity_table(posts, entities, interactions, groups)
    lab = labels.set_index("did")
    idx = prof.index.union(act.index).union(lab.index)
    acc = pd.DataFrame(index=idx.rename("did")).join(prof).join(act).join(lab)
    acc["has_profile"] = acc.index.isin(prof.index)
    acc["has_posts"] = acc.index.isin(act.index)
    acc["has_status_checks"] = acc["n_check_days"].notna()
    acc["handle"] = acc["profile_handle"].fillna(acc["latest_handle"])
    acc["account_age_days_at_first_post"] = (
        (acc["first_ts"] - acc["account_created_ts"]).dt.total_seconds() / 86400)
    count_cols = [c for c in acc.columns if c.startswith("n_") and c not in (
        "n_check_days", "n_valid_checks", "n_status_changes")]
    acc[count_cols] = acc[count_cols].fillna(0)
    return acc.reset_index()
