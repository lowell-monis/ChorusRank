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
