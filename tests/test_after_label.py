import pandas as pd

from chorusrank.features.after_label import after_label_counts


def ts(day):
    return pd.Timestamp(f"2026-10-{day:02d}", tz="UTC")


def test_counts_only_records_at_or_after_the_label():
    first = pd.Series({"a": ts(10)})
    posts = pd.DataFrame({"event_id": [1, 2, 3, 4], "did": ["a", "a", "b", "b"], "ts": [ts(5), ts(10), ts(12), ts(13)]})
    sim = pd.DataFrame({"event_id": [1, 2, 3, 4], "did": ["a", "a", "b", "b"], "nd_cluster": [7, 8, 8, None]})
    communities = pd.DataFrame({"did": ["a"]})
    entities = pd.DataFrame({"did": ["a", "a", "b"], "ts": [ts(1), ts(11), ts(11)]})
    interactions = pd.DataFrame({"src_did": ["a", "b"], "ts": [ts(20), ts(20)]})
    c = after_label_counts(posts, sim, communities, entities, interactions, first)
    assert c["posts"] == {"records": 4, "after_label": 1, "accounts": 1}
    shared = c["posts_in_shared_near_duplicate_clusters"]
    assert shared["records"] == 2 and shared["after_label"] == 1 and shared["clusters"] == 1
    assert c["posts_by_co_activity_community_accounts"]["after_label"] == 1
    assert c["links_and_tags"]["after_label"] == 1 and c["interactions"]["after_label"] == 1
