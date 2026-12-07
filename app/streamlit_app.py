"""
ChorusRank prototype. Look up an account to see its score, why it scored that way, and the posts it copied
with other accounts, or browse the near-duplicate clusters that posted in unusually tight sync.

uv run streamlit run app/streamlit_app.py
"""

import json

import pandas as pd
import streamlit as st

from chorusrank.paths import FIGURES, GRAPH_RUN, SIMILARITY_RUN, snapshot_name, stage_dir

SNAP = snapshot_name()
LABEL = "y_strict"
SHOWN_FEATURES = {
    "s_shared_post_share": "share of posts copied with other accounts",
    "s_copy_partners": "accounts it copied text with",
    "s_min_cluster_q": "lowest timing test q-value of its clusters",
    "s_sync_rule": "flagged by the 20 minute rule",
    "g_weighted_degree": "co-activity strength",
    "g_community_size": "co-activity community size",
    "t_gap_under_60s": "share of gaps under a minute",
    "c_telegram_rate": "share of links to Telegram",
    "p_age_days_at_first_post": "log account age at first post, days",
}


@st.cache_data
def load():
    """
    Read every table the app shows.

    :returns: dict of str to DataFrame or dict, app data
    """
    pp = stage_dir("pp", SNAP)
    posts = pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "handle", "ts", "display_text"])
    accounts = pd.read_parquet(pp / "accounts.parquet", columns=["did", "handle", "label_state"])
    features = pd.read_parquet(stage_dir("features", SNAP) / "features.parquet")
    scores = pd.read_parquet(stage_dir("models", SNAP, LABEL) / "scores.parquet").set_index("did")
    sim = pd.read_parquet(stage_dir("similarity", SNAP, SIMILARITY_RUN) / "posts.parquet", columns=["event_id", "nd_cluster"])
    clusters = pd.read_parquet(stage_dir("significance", SNAP, GRAPH_RUN) / "nd_clusters.parquet")
    report = json.loads((stage_dir("models", SNAP, LABEL) / "report.json").read_text(encoding="utf-8"))
    posts = posts.merge(sim, on="event_id", how="left")
    scores["percentile"] = scores["score"].rank(pct=True) * 100
    return {"posts": posts, "accounts": accounts.set_index("did"), "features": features, "scores": scores,
            "clusters": clusters.set_index("cluster_key"), "report": report}


def find_account(data: dict, query: str) -> str | None:
    """
    DID of an account given its DID or handle.

    :param data: dict, app data
    :param query: str, DID or handle, with or without @
    :returns: str or None, DID when found
    """
    q = query.strip().lstrip("@").lower()
    if q in data["accounts"].index:
        return q
    hit = data["accounts"].index[data["accounts"]["handle"].str.lower() == q]
    return hit[0] if len(hit) else None


def overview(data: dict):
    """Headline numbers and the saved figures."""
    r = data["report"]
    best = r["classifiers"][f"{r['best_classifier']}_pctsg"]["test"]
    c = data["clusters"]
    cols = st.columns(4)
    cols[0].metric("accounts", f"{len(data['scores']):,}")
    cols[1].metric("near-duplicate clusters tested", f"{len(c):,}")
    cols[2].metric("clusters in tight sync", f"{int((c['q'] < 0.05).sum()):,}")
    cols[3].metric("test precision at 50", f"{best['precision_at_50']:.2f}")
    st.caption(f"Snapshot {SNAP}. Scores predict {LABEL}, takedown or suspension. Every score comes from a model "
               "that never saw the account or its campaign group.")
    for path in sorted(FIGURES.glob("*.png")):
        st.image(str(path), caption=path.stem.replace("_", " "))


def account_page(data: dict):
    """Score, evidence, and copied posts of one account."""
    query = st.text_input("handle or DID")
    if not query:
        top = data["scores"].sort_values("score", ascending=False).head(25)
        top = top.join(data["accounts"]["handle"])[["handle", "score", "y"]]
        st.write("Highest scoring accounts")
        st.dataframe(top.rename(columns={"y": "known takedown"}))
        return
    did = find_account(data, query)
    if did is None or did not in data["scores"].index:
        st.warning("account not in the snapshot")
        return
    s = data["scores"].loc[did]
    st.subheader(data["accounts"].loc[did, "handle"])
    cols = st.columns(3)
    cols[0].metric("score", f"{s['score']:.3f}")
    cols[1].metric("percentile", f"{s['percentile']:.1f}")
    cols[2].metric("label", data["accounts"].loc[did, "label_state"])
    f = data["features"].loc[did]
    st.table(pd.DataFrame({"value": [f[k] for k in SHOWN_FEATURES]}, index=list(SHOWN_FEATURES.values())))
    posts = data["posts"][data["posts"]["did"] == did].sort_values("ts")
    st.write("Posts")
    st.dataframe(posts[["ts", "display_text", "nd_cluster"]], hide_index=True)
    shared = posts["nd_cluster"].dropna().unique()
    copies = data["posts"][data["posts"]["nd_cluster"].isin(shared) & (data["posts"]["did"] != did)]
    if len(copies):
        st.write("Near-duplicate posts by other accounts")
        st.dataframe(copies[["ts", "handle", "display_text"]].sort_values("ts"), hide_index=True)


def cluster_page(data: dict):
    """Near-duplicate clusters ranked by the timing test."""
    c = data["clusters"].sort_values(["q", "median_gap_s"])
    only = st.checkbox("only clusters in tight sync, q below 0.05", value=True)
    if only:
        c = c[c["q"] < 0.05]
    st.dataframe(c[["n_accounts", "n_posts", "median_gap_s", "null_median_gap_s", "p", "q", "family"]])
    key = st.selectbox("cluster", c.index)
    if key is not None:
        p = data["posts"][data["posts"]["nd_cluster"] == key].sort_values("ts")
        st.dataframe(p[["ts", "handle", "display_text"]], hide_index=True)


data = load()
st.title("ChorusRank")
page = st.sidebar.radio("page", ["overview", "account lookup", "clusters"])
{"overview": overview, "account lookup": account_page, "clusters": cluster_page}[page](data)
