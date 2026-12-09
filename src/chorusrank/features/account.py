"""
Per-account features from the account's own profile and posts.

Profile features (prefix p) describe the profile. Content features (prefix c) describe what the account
posts. Timing features (prefix t) describe when it posts. Posts at or after an account's first label
evidence are dropped first, so no feature can see the outcome it is used to predict. Moderation, status,
deletion, and engagement fields are never used, because they are recorded after or because of moderation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CASHTAG = r"\$[A-Za-z]{2,6}\b"
LOG_COLUMNS = ["p_followers", "p_follows", "p_profile_posts", "p_age_days_at_first_post", "p_description_len",
               "c_mean_chars", "c_distinct_domains", "t_records", "t_active_days", "t_records_per_active_day",
               "t_gap_median_s", "t_gap_min_s"]


def before_label(posts: pd.DataFrame, label_first_ts: pd.Series) -> pd.DataFrame:
    """
    Drop posts made at or after the account's first label evidence.

    :param posts: DataFrame, posts with did and ts
    :param label_first_ts: Series, time of first label evidence indexed by did, missing for unlabelled accounts
    :returns: DataFrame, posts that happened before any label
    """
    cutoff = posts["did"].map(label_first_ts)
    return posts[cutoff.isna() | (posts["ts"] < cutoff)]


def entropy(values: pd.Series) -> float:
    """
    Shannon entropy in bits of the distribution of values. 0 when every value is the same.

    :param values: Series, categories
    :returns: float, entropy
    """
    p = values.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def handle_entropy(handle: str) -> float:
    """
    Character entropy of the first part of a handle. Random generated handles score high.

    :param handle: str, handle such as name.bsky.social
    :returns: float, entropy in bits
    """
    name = str(handle or "").split(".")[0]
    if not name:
        return 0.0
    return entropy(pd.Series(list(name)))


def profile_features(accounts: pd.DataFrame) -> pd.DataFrame:
    """
    Profile features. Follower and post counts are read once when the profile was fetched.

    :param accounts: DataFrame, accounts table from chorusrank.preprocess
    :returns: DataFrame, p_ columns indexed by did
    """
    a = accounts.set_index("did")
    handle = a["handle"].fillna("")
    name = handle.str.split(".").str[0]
    return pd.DataFrame({
        "p_followers": a["followers_count"],
        "p_follows": a["follows_count"],
        "p_follow_ratio": a["followers_count"] / (a["follows_count"] + 1),
        "p_profile_posts": a["posts_count"],
        "p_age_days_at_first_post": a["account_age_days_at_first_post"],
        "p_has_avatar": a["has_avatar"].astype(float),
        "p_has_banner": a["has_banner"].astype(float),
        "p_description_len": a["description_len"],
        "p_display_name_len": a["display_name_len"],
        "p_handle_len": a["handle_len"],
        "p_handle_digit_share": a["handle_n_digits"] / a["handle_len"].replace(0, np.nan),
        "p_handle_entropy": handle.map(handle_entropy),
        "p_custom_domain": a["handle_is_default_domain"].eq(False).astype(float),
        "p_self_declared_bot": a["is_self_declared_bot"].astype(float),
        "p_has_website": a["website"].notna().astype(float),
        "p_starter_pack": a["joined_via_starter_pack"].notna().astype(float),
        "p_name_digit_run": name.str.contains(r"\d{3,}").astype(float),
    })


def domain_rarity(entities: pd.DataFrame) -> pd.Series:
    """
    Rarity of each website domain over accounts, the log of accounts divided by accounts using it.
    Domains used by few accounts score high.

    :param entities: DataFrame, post entities with did, entity_type, value
    :returns: Series, rarity per domain
    """
    dom = entities[entities["entity_type"] == "domain"]
    n = entities["did"].nunique()
    return np.log(n / dom.groupby("value")["did"].nunique())


def content_features(posts: pd.DataFrame, entities: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    """
    Content features as rates per record, so accounts with many and few posts compare.

    :param posts: DataFrame, posts before the label cutoff
    :param entities: DataFrame, post entities
    :param interactions: DataFrame, interactions between accounts
    :returns: DataFrame, c_ columns indexed by did
    """
    keep = set(posts["event_id"])
    ent = entities[entities["event_id"].isin(keep)]
    text = posts["text"].fillna("")
    letters = text.str.count(r"[A-Za-z]")
    per_post = pd.DataFrame({
        "did": posts["did"],
        "upper": text.str.count(r"[A-Z]") / letters.replace(0, np.nan),
        "chars": text.str.len(),
        "cashtags": text.str.count(CASHTAG),
        "reply": posts["is_reply"].astype(float),
        "quote": posts["is_quote"].astype(float),
        "repost": posts["is_repost"].astype(float),
        "backdated": posts["is_backdated"].astype(float),
        "image": posts["embed_type"].fillna("").str.contains("images|video|gallery").astype(float),
        "link_card": posts["embed_type"].fillna("").str.contains("external").astype(float),
    })
    g = per_post.groupby("did")
    out = pd.DataFrame({
        "c_upper_share": g["upper"].mean(),
        "c_mean_chars": g["chars"].mean(),
        "c_cashtags_per_post": g["cashtags"].mean(),
        "c_reply_rate": g["reply"].mean(),
        "c_quote_rate": g["quote"].mean(),
        "c_repost_rate": g["repost"].mean(),
        "c_backdated_rate": g["backdated"].mean(),
        "c_media_rate": g["image"].mean(),
        "c_link_card_rate": g["link_card"].mean(),
    })
    out["c_word_variety"] = posts.groupby("did")["norm_text"].agg(word_variety)

    n_records = posts.groupby("did").size()
    counts = ent.groupby(["did", "entity_type"]).size().unstack(fill_value=0).reindex(n_records.index, fill_value=0)
    for kind in ("url", "hashtag", "mention", "emoji"):
        out[f"c_{kind}s_per_post"] = (counts[kind] if kind in counts else 0) / n_records
    dom = ent[ent["entity_type"] == "domain"]
    out["c_shortener_rate"] = dom.groupby("did")["is_shortener"].mean()
    out["c_telegram_rate"] = dom["value"].eq("t.me").groupby(dom["did"]).mean()
    out["c_domain_rarity"] = dom["value"].map(domain_rarity(entities)).groupby(dom["did"]).mean()
    out["c_distinct_domains"] = dom.groupby("did")["value"].nunique()

    own = interactions[interactions["event_id"].isin(keep) & (interactions["type"] == "reply")]
    out["c_self_reply_share"] = own.groupby("src_did")["is_self"].mean()
    out = out.reindex(n_records.index)
    none_is_zero = ["c_shortener_rate", "c_telegram_rate", "c_distinct_domains", "c_self_reply_share"]
    out[none_is_zero] = out[none_is_zero].fillna(0)
    return out


def word_variety(texts: pd.Series) -> float:
    """
    Distinct words divided by all words over an account's posts. Accounts repeating one template score low.

    :param texts: Series, normalized texts
    :returns: float, share of distinct words, missing when there are no words
    """
    words = " ".join(texts.dropna()).split()
    return len(set(words)) / len(words) if words else np.nan


def interval_stats(ts: pd.Series) -> dict:
    """
    Statistics of the gaps between an account's consecutive records.

    Burstiness is (s - m) / (s + m) for gap mean m and standard deviation s. It is -1 for perfectly regular
    posting, about 0 for random posting, and near 1 for bursts. The lag-one autocorrelation of the gaps,
    from the time series lecture, is high when long and short gaps come in runs.

    :param ts: Series, record times of one account
    :returns: dict, gap median, min, coefficient of variation, burstiness, share under 60 seconds,
        lag-one autocorrelation, missing values when there are too few records
    """
    gaps = np.diff(np.sort(ts.dropna().dt.as_unit("ns").astype("int64").to_numpy() / 1e9))
    if len(gaps) == 0:
        return {}
    m, s = gaps.mean(), gaps.std()
    out = {"t_gap_median_s": float(np.median(gaps)), "t_gap_min_s": float(gaps.min()),
           "t_gap_cv": s / m if m > 0 else np.nan, "t_burstiness": (s - m) / (s + m) if s + m > 0 else np.nan,
           "t_gap_under_60s": float((gaps < 60).mean())}
    if len(gaps) >= 3 and gaps[:-1].std() > 0 and gaps[1:].std() > 0:
        out["t_gap_autocorr"] = float(np.corrcoef(gaps[:-1], gaps[1:])[0, 1])
    return out


def timing_features(posts: pd.DataFrame) -> pd.DataFrame:
    """
    Timing features. Gap statistics are missing for accounts with one record, which t_single_record marks.

    :param posts: DataFrame, posts before the label cutoff with did and ts
    :returns: DataFrame, t_ columns indexed by did
    """
    timed = posts.dropna(subset=["ts"])
    g = timed.groupby("did")
    out = pd.DataFrame({
        "t_records": posts.groupby("did").size(),
        "t_active_days": g["ts"].agg(lambda s: s.dt.date.nunique()),
        "t_hour_entropy": g["ts"].agg(lambda s: entropy(s.dt.hour)),
    })
    out["t_records_per_active_day"] = out["t_records"] / out["t_active_days"]
    out["t_single_record"] = (out["t_records"] == 1).astype(float)
    gaps = pd.DataFrame.from_dict({did: interval_stats(s) for did, s in g["ts"]}, orient="index")
    return out.join(gaps)


def log_counts(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Replace heavy-tailed counts with log(1 + x), so a few huge accounts do not dominate linear models.

    :param df: DataFrame, features
    :param columns: list of str, columns to transform
    :returns: DataFrame, transformed copy
    """
    df = df.copy()
    for c in columns:
        if c in df:
            df[c] = np.log1p(df[c].clip(lower=0))
    return df
