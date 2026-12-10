"""
Train, validation, and test splits that keep every campaign group on one side.

Accounts in one campaign share text and timing, so a random split would put near copies of a test account
in the training data and overstate the score. Splitting by group prevents this. The test set is set aside
once. Model settings are chosen by cross-validation inside the training set only.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def grouped_folds(y: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = 881) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    k folds with whole groups per fold and about the same share of positives in each.

    :param y: numpy array, 0 or 1 per account
    :param groups: numpy array, group id per account
    :param k: int, number of folds
    :param seed: int, shuffling seed
    :returns: list of (numpy array, numpy array), training and held-out positions per fold
    """
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def holdout(y: np.ndarray, groups: np.ndarray, test_share: float = 0.2, seed: int = 881) -> tuple[np.ndarray, np.ndarray]:
    """
    One grouped split into training and test positions.

    :param y: numpy array, 0 or 1 per account
    :param groups: numpy array, group id per account
    :param test_share: float, rough share of accounts in the test set
    :param seed: int, shuffling seed
    :returns: (numpy array, numpy array), training and test positions
    """
    return grouped_folds(y, groups, round(1 / test_share), seed)[0]


def leave_one_out(values: np.ndarray, groups: np.ndarray | None = None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Train on every slice but one and test on the one left out, for each slice in turn. A campaign group can
    have accounts in several slices, so when groups are given, accounts whose group has any member in the
    test slice are left out of training.

    :param values: numpy array, slice name per account such as T1 or F2, missing values are never tested
    :param groups: numpy array or None, campaign group per account
    :returns: list of (str, numpy array, numpy array), slice name, training positions, test positions
    """
    out = []
    for name in sorted({v for v in values if isinstance(v, str)}):
        in_test = values == name
        keep = values != name
        if groups is not None:
            keep &= ~np.isin(groups, groups[in_test])
        out.append((name, np.flatnonzero(keep), np.flatnonzero(in_test)))
    return out
