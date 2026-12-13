"""
Model selection and testing. Settings are chosen by grouped cross-validation inside the training accounts,
the chosen model is refitted on all training accounts, and only then scored once on the test accounts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from .detectors import CLASSIFIERS, make_classifier, positive_score, settings
from .metrics import at_threshold, best_f1_threshold, bootstrap_interval, summary
from .splits import grouped_folds


def target(table: pd.DataFrame, label: str, unknown: str = "negative") -> pd.DataFrame:
    """
    Accounts and 0 or 1 targets for one label. Accounts with an unknown label are treated as negative, the
    usual choice when only positives are confirmed, or dropped once confirmed negatives exist. Accounts labelled
    before any of their posts are always left out, because the features use only activity before the label and
    would be empty for them alone, which would tell the model they are labelled.

    :param table: DataFrame, feature table with the label column
    :param label: str, y_strict, y_sustained, y_coord, or y_broad
    :param unknown: str, negative or drop
    :returns: DataFrame, table rows kept with a y column
    """
    if "no_activity_before_label" in table:
        table = table[~table["no_activity_before_label"].fillna(False).astype(bool)]
    if unknown == "drop":
        table = table[table[label].notna()]
    return table.assign(y=table[label].eq(1).astype(int))


@dataclass
class Fitted:
    """
    One trained and tested model.

    :param name: str, classifier name
    :param columns: list of str, features used
    :param params: dict, chosen settings
    :param validation_ap: float, mean average precision over the validation folds for the chosen settings
    :param threshold: float, F1-best threshold from the validation folds
    :param model: estimator, model refitted on all training accounts
    :param test_score: numpy array, scores of the test accounts
    :param test: dict, test measures
    """

    name: str
    columns: list
    params: dict
    validation_ap: float
    threshold: float
    model: object = field(repr=False)
    test_score: np.ndarray = field(repr=False)
    test: dict = field(default_factory=dict)


def validation_scores(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, folds) -> np.ndarray:
    """
    Out-of-fold scores, each account scored by a model trained on the other folds.

    :param name: str, classifier name
    :param params: dict, settings
    :param X: DataFrame, features of the training accounts
    :param y: numpy array, targets
    :param folds: list of (numpy array, numpy array), training and validation positions
    :returns: numpy array, score per account
    """
    out = np.zeros(len(y))
    for fit_idx, val_idx in folds:
        model = make_classifier(name, params).fit(X.iloc[fit_idx], y[fit_idx])
        out[val_idx] = positive_score(model, X.iloc[val_idx])
    return out


def select_and_test(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, train: np.ndarray,
                    test: np.ndarray, k: int = 5, intervals: bool = True) -> Fitted:
    """
    Choose settings on validation folds inside train, refit on train, and score test.

    :param name: str, classifier name
    :param X: DataFrame, features of all accounts
    :param y: numpy array, targets of all accounts
    :param groups: numpy array, group id of all accounts
    :param train: numpy array, training positions
    :param test: numpy array, test positions
    :param k: int, validation folds
    :param intervals: bool, add a bootstrap interval for test average precision
    :returns: Fitted, chosen model and its test measures
    """
    Xtr, ytr = X.iloc[train], y[train]
    folds = grouped_folds(ytr, groups[train], k)
    best = None
    for params in settings(CLASSIFIERS[name][1]):
        oof = validation_scores(name, params, Xtr, ytr, folds)
        ap = average_precision_score(ytr, oof)
        if best is None or ap > best[1]:
            best = (params, ap, oof)
    params, ap, oof = best
    threshold = best_f1_threshold(ytr, oof)
    model = make_classifier(name, params).fit(Xtr, ytr)
    score = positive_score(model, X.iloc[test])
    measures = summary(y[test], score) | {"at_validation_threshold": at_threshold(y[test], score, threshold)}
    if intervals:
        measures["average_precision_interval"] = bootstrap_interval(y[test], score, groups[test])
    return Fitted(name, list(X.columns), params, float(ap), threshold, model, score, measures)


def test_scores(y: np.ndarray, score: np.ndarray, groups: np.ndarray) -> dict:
    """
    Test measures of a ranking that needs no training, such as a rule or a detector.

    :param y: numpy array, targets of the test accounts
    :param score: numpy array, scores of the test accounts
    :param groups: numpy array, group ids of the test accounts
    :returns: dict, measures with a bootstrap interval for average precision
    """
    return summary(y, score) | {"average_precision_interval": bootstrap_interval(y, score, groups)}


def out_of_fold(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, k: int = 5) -> np.ndarray:
    """
    A score for every account from a model that never saw it or its group. Used for error analysis and as
    the prototype's account score.

    :param name: str, classifier name
    :param params: dict, settings
    :param X: DataFrame, features of all accounts
    :param y: numpy array, targets
    :param groups: numpy array, group ids
    :param k: int, folds
    :returns: numpy array, score per account
    """
    return validation_scores(name, params, X, y, grouped_folds(y, groups, k))


def scores_for_all(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                   keep: np.ndarray, k: int = 5) -> np.ndarray:
    """
    A score for every account, out of fold for the accounts used in modelling, and from a model refitted on all of
    them for the accounts left out, so no account is scored by a model trained on its own label.

    :param name: str, classifier name
    :param params: dict, settings
    :param X: DataFrame, features of all accounts
    :param y: numpy array, targets
    :param groups: numpy array, group ids
    :param keep: numpy array of bool, accounts used in modelling
    :param k: int, folds
    :returns: numpy array, score per account
    """
    out = np.zeros(len(y))
    out[keep] = out_of_fold(name, params, X[keep], y[keep], groups[keep], k)
    if (~keep).any():
        model = make_classifier(name, params).fit(X[keep], y[keep])
        out[~keep] = positive_score(model, X[~keep])
    return out


def importance(fitted: Fitted, X: pd.DataFrame, y: np.ndarray, repeats: int = 5) -> pd.DataFrame:
    """
    Permutation importance on test accounts, the drop in average precision when one feature's values are
    shuffled. Features the model relies on cause large drops.

    :param fitted: Fitted, trained model
    :param X: DataFrame, test features
    :param y: numpy array, test targets
    :param repeats: int, shuffles per feature
    :returns: DataFrame, feature, importance mean and standard deviation, largest first
    """
    r = permutation_importance(fitted.model, X, y, scoring="average_precision", n_repeats=repeats,
                               random_state=881, n_jobs=-1)
    out = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
