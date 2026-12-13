import numpy as np
import pandas as pd
import pytest

from chorusrank.models.extension import Calibrator, Extension, label_free_folds, stacked_feature


def synthetic(n_groups=60, size=4, seed=0):
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.repeat([f"g{i}" for i in range(n_groups)], size))
    groups.index = [f"a{i}" for i in range(len(groups))]
    coordinated_group = rng.random(n_groups) < 0.3
    truth = pd.Series(np.repeat(coordinated_group, size).astype(int), index=groups.index)
    scores = pd.DataFrame({"m1": truth + rng.normal(0, 0.6, len(truth)),
                           "m2": truth * 0.5 + rng.normal(0, 1, len(truth)),
                           "m3": rng.normal(0, 1, len(truth))}, index=groups.index)
    gold_index = groups.index[: len(groups) // 2]
    gold = truth.loc[gold_index]
    weight = pd.Series(rng.uniform(1, 5, len(gold)), index=gold_index)
    return scores, gold, weight, groups


def test_folds_hold_whole_groups_and_ignore_labels():
    _, _, _, groups = synthetic()
    folds = label_free_folds(groups)
    assert (folds.groupby(groups).nunique() == 1).all()
    assert folds.nunique() == 5


def test_no_account_sees_its_own_label_or_its_group():
    scores, gold, weight, groups = synthetic()
    base = Extension().fit(scores, gold, weight, groups)
    for account in gold.index[:: 7]:
        same_group = gold.index[groups.reindex(gold.index) == groups[account]]
        flipped = gold.copy()
        flipped.loc[same_group] = 1 - flipped.loc[same_group]
        again = Extension().fit(scores, flipped, weight, groups)
        assert np.allclose(base.oof.loc[same_group], again.oof.loc[same_group])
        assert np.allclose(base.calibrated_oof.loc[same_group], again.calibrated_oof.loc[same_group])


def test_extension_learns_and_keeps_gold_labels():
    scores, gold, weight, groups = synthetic()
    ext = Extension().fit(scores, gold, weight, groups)
    assert ext.report["brier_combined"] < ext.report["brier_base_rate_only"]
    labels = ext.extended_labels(gold)
    assert (labels.loc[gold.index] == gold).all()
    assert set(labels.unique()) <= {0, 1}
    review = ext.review_list(gold.index, size=10)
    assert len(review) == 10 and not set(review.index) & set(gold.index)


def test_calibration_with_one_class_returns_the_base_rate():
    cal = Calibrator().fit(np.arange(5.0), np.zeros(5), np.ones(5))
    assert np.allclose(cal.predict(np.arange(3.0)), 0)


def test_isotonic_is_increasing():
    rng = np.random.default_rng(1)
    s = rng.normal(size=200)
    y = (s + rng.normal(0, 0.5, 200) > 0).astype(int)
    p = Calibrator("isotonic").fit(s, y, np.ones(200)).predict(np.sort(s))
    assert np.all(np.diff(p) >= -1e-12)


def test_combined_probability_is_never_a_feature_for_the_extended_label():
    p = pd.Series([0.1, 0.9])
    assert stacked_feature(p, "gold").name == "x_combined_probability"
    with pytest.raises(ValueError):
        stacked_feature(p, "extended")


def test_penalty_is_chosen_inside_each_training_fold():
    scores, gold, weight, groups = synthetic()
    ext = Extension().fit(scores, gold, weight, groups)
    assert len(ext.chosen_C) == 5
    assert ext.report["combiner_penalty_by_fold"] == ext.chosen_C
