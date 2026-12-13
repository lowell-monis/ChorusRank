import pandas as pd

from chorusrank.graph.dynamic import daily_slices, dynamic_features, jaccard, lifecycle_table, track


def fs(*names):
    return frozenset(names)


def test_continuation_survives_one_missing_slice_and_dies_after_two():
    comms = {"1": {"1/a": fs("a", "b", "c")}, "2": {}, "3": {"3/a": fs("a", "b", "c")}, "4": {}, "5": {}}
    dyn, events = track(comms, ["1", "2", "3", "4", "5"])
    assert len(dyn) == 1
    assert list(events["event"]) == ["birth", "continuation", "death"]
    assert events.iloc[-1]["slice"] == "5"


def test_merge_and_split():
    comms = {"1": {"1/a": fs("a", "b", "c"), "1/b": fs("d", "e", "f")},
             "2": {"2/a": fs("a", "b", "c", "d", "e", "f")},
             "3": {"3/a": fs("a", "b", "c"), "3/b": fs("d", "e", "f")}}
    dyn, events = track(comms, ["1", "2", "3"], theta=0.3)
    kinds = list(events["event"])
    assert kinds.count("merge") == 1 and kinds.count("split") == 1
    assert sum(d.merges for d in dyn) == 1 and sum(d.splits for d in dyn) == 1


def test_high_threshold_breaks_a_changing_group_into_two():
    comms = {"1": {"1/a": fs("a", "b", "c", "d")}, "2": {"2/a": fs("a", "b", "x", "y")}}
    assert len(track(comms, ["1", "2"], theta=0.5)[0]) == 2
    assert len(track(comms, ["1", "2"], theta=0.3)[0]) == 1
    assert jaccard(fs("a", "b", "c", "d"), fs("a", "b", "x", "y")) == 2 / 6


def test_features_and_table():
    edges = {"1": pd.DataFrame({"a": ["a", "a"], "b": ["b", "c"], "coactions": [1, 1], "weight": [1.0, 1.0]}),
             "2": pd.DataFrame({"a": ["a"], "b": ["b"], "coactions": [1], "weight": [1.0]})}
    comms = {"1": {"1/a": fs("a", "b", "c")}, "2": {"2/a": fs("a", "b", "c")}}
    dyn, events = track(comms, ["1", "2"])
    f = dynamic_features(edges, dyn, ["1", "2"])
    assert f.loc["a", "d_days_with_link"] == 2 and f.loc["c", "d_days_with_link"] == 1
    assert f.loc["a", "d_recurring_partner_share"] == 0.5 and f.loc["a", "d_longest_link_days"] == 2
    assert f.loc["c", "d_community_lifetime"] == 2 and f.loc["c", "d_community_stability"] == 1
    assert lifecycle_table(events, ["1", "2"]).loc["2", "continuation"] == 1


def test_daily_slices_start_with_an_earlier_slice():
    s = daily_slices("2026-10-22", "2026-10-29")
    assert s[0][0] == "earlier" and len(s) == 9 and s[-1][0] == "10-29"


def test_text_only_same_day_links_posts_hours_apart_but_five_minutes_does_not():
    from chorusrank.graph.dynamic import daily_slices, slice_graphs

    day = pd.Timestamp("2026-10-23", tz="UTC").value / 1e9
    nd = pd.DataFrame({"event_id": range(6), "did": ["a", "b", "c", "a", "b", "c"],
                       "item": [1, 1, 1, 2, 2, 2], "ts": [day + 3600 * h for h in (1, 4, 8, 2, 5, 9)]})
    slices = daily_slices("2026-10-22", "2026-10-24")
    edges_5, comms_5 = slice_graphs({"nd": nd}, slices, window=300)
    edges_day, comms_day = slice_graphs({"nd": nd}, slices, window=86400)
    assert len(edges_5["10-23"]) == 0
    assert len(edges_day["10-23"]) == 3
    assert list(comms_day["10-23"].values()) == [frozenset({"a", "b", "c"})]


def test_logistic_recovers_a_known_effect_and_its_interval():
    import numpy as np

    from chorusrank.graph.dynamic import logistic_with_interval

    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(-1 + 0.8 * x)))).astype(float)
    beta, se = logistic_with_interval(np.column_stack([np.ones_like(x), x]), y)
    assert abs(beta[1] - 0.8) < 3 * se[1]


def test_removal_by_activity_counts_every_cell():
    from chorusrank.graph.dynamic import removal_by_activity

    life = pd.Series([0, 0, 0, 1, 3, 3, 0, 2])
    records = pd.Series([1, 1, 4, 4, 7, 9, None, 1])
    removed = pd.Series([False, True, False, False, True, False, False, True])
    out = removal_by_activity(life, records, removed)
    cells = out["by_records_and_lifetime"]
    assert sum(c["accounts"] for band in cells.values() for c in band.values()) == 8
    assert cells["6 or more"]["three or more days"] == {"accounts": 2, "removed": 1, "removed_share": 0.5}
    assert "lifetime_interval" in out["logistic"]
