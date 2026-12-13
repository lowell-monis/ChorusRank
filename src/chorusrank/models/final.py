"""
Final models trained on the extended labels, with feature selection and class imbalance handled inside the
training data only.

Every step that learns from data, the imputer, the scaler, the feature selector and the resampler, sits inside
one pipeline. The pipeline is fitted on training accounts only, so validation and test accounts never shape
which features are kept or which accounts are resampled. Resampling happens only when the pipeline is fitted,
never when it scores accounts (imbalanced-learn pipelines work this way).

Feature selection follows the three families of Guyon and Elisseeff (2003). A filter ranks features before any
model is trained, here by mutual information with the label after dropping one feature of every highly
correlated pair. A wrapper searches feature subsets with a model, here recursive feature elimination with a
logistic regression. An embedded method selects while training, here an L1 penalty on logistic regression or
the impurity importance of a random forest.

Class imbalance is handled in one of four ways (He and Garcia 2009): class weights, random undersampling of
the majority class, SMOTE oversampling of the minority class (Chawla et al. 2002), or a cut-off on the score
tuned on validation accounts.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SELECTORS = ["none", "filter", "wrapper", "l1", "forest_importance"]
BALANCE = ["class_weight", "undersample", "smote", "cutoff"]


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """
    Drop the later feature of every pair whose correlation on the training accounts exceeds a limit.

    :param limit: float, largest absolute correlation allowed between two kept features
    """

    def __init__(self, limit: float = 0.95):
        self.limit = limit

    def fit(self, X, y=None):
        """
        Choose the features to keep.

        :param X: numpy array, training features
        :param y: ignored
        :returns: CorrelationFilter, self
        """
        X = np.asarray(X, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep = []
        for j in range(X.shape[1]):
            if all(r[j, i] <= self.limit for i in keep):
                keep.append(j)
        self.support_ = np.zeros(X.shape[1], bool)
        self.support_[keep] = True
        return self

    def transform(self, X):
        """
        Keep the chosen features.

        :param X: numpy array, features
        :returns: numpy array, kept features
        """
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        """
        Which input features are kept.

        :returns: numpy array of bool, one per input feature
        """
        return self.support_


def mutual_information(X, y):
    """
    Mutual information of each feature with the label, with a fixed seed so the ranking repeats.

    :param X: numpy array, features
    :param y: numpy array, labels
    :returns: numpy array, one value per feature
    """
    return mutual_info_classif(X, y, random_state=881)


def fewer_negatives(y, share: float) -> dict:
    """
    Negatives to keep so positives make up the given share of negatives, never more negatives than exist.

    :param y: numpy array, labels
    :param share: float, positives per negative wanted
    :returns: dict, class 0 to the number of negatives kept
    """
    y = np.asarray(y)
    return {0: int(min((y == 0).sum(), max((y == 1).sum() / share, 1)))}


def more_positives(y, share: float) -> dict:
    """
    Positives to reach the given share of negatives, never fewer positives than exist.

    :param y: numpy array, labels
    :param share: float, positives per negative wanted
    :returns: dict, class 1 to the number of positives after oversampling
    """
    y = np.asarray(y)
    return {1: int(max((y == 1).sum(), (y == 0).sum() * share))}


def selector_steps(selector: str, k: int) -> list:
    """
    Pipeline steps for one feature selection method.

    :param selector: str, one of SELECTORS
    :param k: int, features kept by the filter, the wrapper and the forest importance
    :returns: list of (str, estimator), steps
    """
    if selector == "none":
        return []
    if selector == "filter":
        return [("correlation", CorrelationFilter(0.95)), ("select", SelectKBest(mutual_information, k=k))]
    if selector == "wrapper":
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
        return [("select", RFE(model, n_features_to_select=k, step=0.1))]
    if selector == "l1":
        model = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, class_weight="balanced")
        return [("select", SelectFromModel(model))]
    if selector == "forest_importance":
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, class_weight="balanced_subsample",
                                       n_jobs=-1, random_state=881)
        return [("select", SelectFromModel(model, max_features=k, threshold=-np.inf))]
    raise ValueError(f"selector must be one of {SELECTORS}")


def final_pipeline(selector: str = "none", balance: str = "class_weight", k: int = 20, minority_share: float = 0.1,
                   seed: int = 881) -> Pipeline:
    """
    Imputer, scaler, feature selection, resampling and a random forest in one pipeline.

    :param selector: str, one of SELECTORS
    :param balance: str, one of BALANCE
    :param k: int, features kept by the selectors that keep a fixed number
    :param minority_share: float, positives per negative after resampling
    :param seed: int, random seed
    :returns: Pipeline, unfitted
    """
    if balance not in BALANCE:
        raise ValueError(f"balance must be one of {BALANCE}")
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]
    steps += selector_steps(selector, k)
    if balance == "undersample":
        steps.append(("resample", RandomUnderSampler(sampling_strategy=partial(fewer_negatives, share=minority_share),
                                                        random_state=seed)))
    elif balance == "smote":
        steps.append(("resample", SMOTE(sampling_strategy=partial(more_positives, share=minority_share),
                                           k_neighbors=5, random_state=seed)))
    weight = "balanced_subsample" if balance == "class_weight" else None
    steps.append(("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight=weight,
                                                  n_jobs=-1, random_state=seed)))
    return Pipeline(steps)


def kept_features(pipe: Pipeline, columns: list) -> list:
    """
    Names of the features the fitted pipeline's selection kept, in input order.

    :param pipe: Pipeline, fitted
    :param columns: list of str, input feature names
    :returns: list of str, kept names
    """
    names = np.array(columns)
    for step in ("correlation", "select"):
        if step in pipe.named_steps:
            names = names[pipe.named_steps[step].get_support()]
    return list(names)


def removal_features(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Bluesky's removal decision as two input features, the strict removal flag and whether a removed account
    was later active again.

    :param labels: DataFrame, label table indexed by account with y_strict and reactivated
    :returns: DataFrame, r_removed and r_reversed, 0 or 1
    """
    removed = labels["y_strict"].eq(1)
    return pd.DataFrame({"r_removed": removed.astype(int),
                         "r_reversed": (removed & labels["reactivated"].astype(bool)).astype(int)},
                        index=labels.index)
