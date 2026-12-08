"""Checks for gold set sampling, evidence workbooks, and agreement measures."""

import numpy as np
import pandas as pd
import pytest

from chorusrank.gold import (account_pools, cluster_strata, kappa_interval, post_link, read_labels,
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
