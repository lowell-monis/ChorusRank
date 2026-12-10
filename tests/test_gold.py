"""Checks for gold set sampling, evidence workbooks, and agreement measures."""

import numpy as np
import pandas as pd
import pytest

from chorusrank.gold import (account_pools, cluster_strata, item_names, kappa_interval, post_link, read_labels,
                             stratified_sample, weighted_share, write_workbook)


def test_account_pools_each_account_once_in_order():
    accounts = pd.DataFrame({"did": list("abcdef"), "y_strict": [1, 1, np.nan, np.nan, np.nan, np.nan],
                             "n_events": [5, 1, 9, 4, 1, 2]})
    unusual = pd.Series([0, 0, 0, 9, 0, 0], index=list("abcdef"), dtype=float)
    pools = account_pools(accounts, {"a"}, unusual, unusual_share=0.25)
    assert pools.to_dict() == {"a": "co_activity", "b": "removed", "c": "active", "d": "unusual",
                               "e": "light", "f": "light"}


def test_stratified_sample_probabilities():
    strata = pd.Series(["x"] * 10 + ["y"] * 3, index=range(13))
    s = stratified_sample(strata, {"x": 4, "y": 5})
    assert s.groupby("stratum").size().to_dict() == {"x": 4, "y": 3}
    assert s.set_index("stratum")["inclusion_probability"].groupby(level=0).first().to_dict() == {"x": 0.4, "y": 1.0}
    assert s["id"].is_unique


def test_cluster_strata_names():
    clusters = pd.DataFrame({"cluster_key": [7, 8, 9], "n_accounts": [2, 5, 40], "q": [0.01, 0.5, 0.01]})
    assert cluster_strata(clusters).to_dict() == {7: "2-3 accounts in_sync", 8: "4-9 accounts not_in_sync",
                                                  9: "10+ accounts in_sync"}


def test_post_link():
    assert post_link("at://did:plc:abc/app.bsky.feed.post/3k") == "https://bsky.app/profile/did:plc:abc/post/3k"
    assert post_link(None) == ""


def test_weighted_share_counts_each_item_for_its_stratum():
    flag = pd.Series([True, False, False])
    probability = pd.Series([0.5, 0.5, 0.01])
    assert weighted_share(flag, probability) == pytest.approx(2 / 104)


def test_kappa_full_and_chance_agreement():
    a = pd.Series(["x", "y"] * 20, index=range(40))
    assert kappa_interval(a, a)["kappa"] == 1.0
    b = pd.Series(["x", "x", "y", "y"] * 10, index=range(40))
    assert kappa_interval(a, b)["kappa"] == pytest.approx(0.0)


def test_workbook_round_trip(tmp_path):
    sheet = pd.DataFrame({"item": ["A001", "A002"], "text": ["hi", None], "label": ["", ""]})
    path = tmp_path / "pack.xlsx"
    write_workbook(path, {"instructions": ["read me"], "accounts": sheet}, {"accounts": ["YES", "NO"]})
    assert read_labels(path, "accounts").empty


def test_weighted_ranking_matches_unweighted_when_probabilities_are_equal():
    from sklearn.metrics import average_precision_score

    from chorusrank.gold import weighted_ranking
    gold = pd.Series([True, False, True, False, False], index=list("abcde"))
    score = pd.Series([0.9, 0.8, 0.7, 0.2, 0.1], index=list("abcde"))
    r = weighted_ranking(gold, score, pd.Series(0.5, index=gold.index))
    assert r["average_precision"] == pytest.approx(average_precision_score(gold, score))
    assert r["random_average_precision"] == pytest.approx(0.4) and r["coordinated"] == 2


def test_weighted_ranking_counts_rare_strata_more():
    from chorusrank.gold import weighted_ranking
    gold = pd.Series([True, False, False], index=list("abc"))
    score = pd.Series([0.5, 0.9, 0.1], index=list("abc"))
    heavy = pd.Series([1.0, 0.01, 1.0], index=list("abc"))   # b stands for 100 accounts
    light = pd.Series([1.0, 1.0, 1.0], index=list("abc"))
    heavy_ap = weighted_ranking(gold, score, heavy)["average_precision"]
    assert heavy_ap < weighted_ranking(gold, score, light)["average_precision"]


def test_weighted_flag_and_share_by():
    from chorusrank.gold import share_by, weighted_flag
    gold = pd.Series([True, True, False, False], index=list("abcd"))
    flag = pd.Series([True, False, True, False], index=list("abcd"))
    p = pd.Series(0.5, index=gold.index)
    f = weighted_flag(gold, flag, p)
    assert f["precision"] == pytest.approx(0.5) and f["recall"] == pytest.approx(0.5) and f["flagged"] == 2
    s = share_by(gold, pd.Series(["x", "x", "y", "y"], index=gold.index), p)
    assert s["x"]["weighted_share"] == 1.0 and s["y"]["weighted_share"] == 0.0


def test_kappa_interval_when_everyone_uses_one_label():
    a = pd.Series(["COORDINATED"] * 5)
    r = kappa_interval(a, a.copy())
    assert r["items"] == 5 and r["agreement"] == 1.0 and r["kappa"] is None and r["kappa_interval"] is None


def test_later_batch_skips_earlier_draws():
    """A second batch draws new items only, numbers them after the first, and gives the combined probability."""
    strata = pd.Series(["x"] * 10 + ["y"] * 20, index=[f"i{k}" for k in range(30)])
    first = stratified_sample(strata, {"x": 4, "y": 5})
    second = stratified_sample(strata, {"x": 4, "y": 5}, seed=882, exclude=first["id"])
    assert not set(first["id"]) & set(second["id"])
    probs = second.groupby("stratum")["inclusion_probability"].first()
    assert probs["x"] == pytest.approx(8 / 10) and probs["y"] == pytest.approx(10 / 20)
    named = item_names(second, "A", start=10)
    assert named["item"].min() == "A010" and len(named) == 9


def test_combined_probability_counts_every_batch():
    """Two batches of 2 from a stratum of 10 give each item 4 in 10, and one batch alone gives 2 in 10."""
    from chorusrank.gold import combined_probability
    key = pd.DataFrame({"kind": ["account"] * 4 + ["cluster"], "stratum": ["x"] * 4 + ["x"],
                        "stratum_size": [10, 10, 10, 10, 5]})
    assert combined_probability(key).tolist() == [0.4, 0.4, 0.4, 0.4, 0.2]
    assert combined_probability(key.iloc[:2]).tolist() == [0.2, 0.2]
    moved = pd.DataFrame({"kind": ["cluster"] * 2, "stratum": ["y"] * 2, "stratum_size": [79, 80]})
    assert combined_probability(moved).tolist() == [2 / 80, 2 / 80]
