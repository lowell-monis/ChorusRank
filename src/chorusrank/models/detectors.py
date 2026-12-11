"""
Supervised classifiers and unsupervised anomaly detectors, all with the same fit and score interface.

Classifiers learn from labelled accounts. Logistic regression is a weighted sum of features, a random
forest averages many decision trees grown on random subsets, and gradient boosting adds small trees one at
a time, each fixing the errors of the previous ones. Positives are weighted up so the rare class counts.
RIPPER learns readable if-then rules, and negatives are undersampled for it instead, see rules.py.

Anomaly detectors, from the anomaly detection lecture, never see labels and flag accounts that look unlike
the rest. The isolation forest counts how few random splits isolate an account. The local outlier factor
compares an account's neighbourhood density with that of its neighbours. The nearest neighbour score is the
distance to the k-th nearest account. The reconstruction score is how badly a few principal components
rebuild the account's features.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .rules import RipperClassifier


def prepared(model):
    """
    Pipeline that fills missing values with the median, adds a missing marker column, and puts every
    feature on the same scale before the model.

    :param model: estimator, model to wrap
    :returns: Pipeline, wrapped model
    """
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)


CLASSIFIERS = {
    "logistic": (lambda C=1.0: prepared(LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
                 {"C": [0.01, 0.1, 1.0]}),
    "forest": (lambda min_samples_leaf=5: RandomForestClassifier(
                   n_estimators=300, min_samples_leaf=min_samples_leaf, class_weight="balanced_subsample",
                   n_jobs=-1, random_state=881),
               {"min_samples_leaf": [2, 10]}),
    "boosting": (lambda learning_rate=0.05, max_leaf_nodes=15: HistGradientBoostingClassifier(
                     learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, class_weight="balanced",
                     max_iter=300, early_stopping=False, random_state=881),
                 {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15]}),
    "ripper": (lambda neg_ratio=10: RipperClassifier(neg_ratio=neg_ratio), {"neg_ratio": [5, 20]}),
}


def settings(grid: dict) -> list[dict]:
    """
    Every combination of the values in a settings grid.

    :param grid: dict of str to list, candidate values per setting
    :returns: list of dict, one dict per combination
    """
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def make_classifier(name: str, params: dict):
    """
    A classifier by name with the given settings.

    :param name: str, key of CLASSIFIERS
    :param params: dict, settings
    :returns: estimator, unfitted model
    """
    return CLASSIFIERS[name][0](**params)


def positive_score(model, X) -> np.ndarray:
    """
    Predicted probability of the positive class.

    :param model: estimator, fitted classifier
    :param X: DataFrame, features
    :returns: numpy array, scores
    """
    return model.predict_proba(X)[:, 1]


class Detector:
    """
    Unsupervised anomaly detector. It is fitted on training accounts without labels and scores new
    accounts, higher meaning more unusual.

    :param kind: str, isolation_forest, local_outlier, nearest_neighbour, or reconstruction
    :param k: int, neighbours for the neighbour methods
    :param components: int, principal components for reconstruction
    """

    KINDS = ("isolation_forest", "local_outlier", "nearest_neighbour", "reconstruction")

    def __init__(self, kind: str, k: int = 20, components: int = 5):
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}")
        self.kind, self.k, self.components = kind, k, components
        self.prep = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())

    def fit(self, X):
        """
        Learn what typical accounts look like.

        :param X: DataFrame, training features
        :returns: Detector, self
        """
        Z = self.prep.fit_transform(X)
        if self.kind == "isolation_forest":
            self.model = IsolationForest(n_estimators=300, random_state=881).fit(Z)
        elif self.kind == "local_outlier":
            self.model = LocalOutlierFactor(n_neighbors=self.k, novelty=True).fit(Z)
        elif self.kind == "nearest_neighbour":
            self.model = NearestNeighbors(n_neighbors=self.k).fit(Z)
        else:
            self.model = PCA(n_components=self.components, random_state=881).fit(Z)
        return self

    def score(self, X) -> np.ndarray:
        """
        Anomaly score of each account.

        :param X: DataFrame, features
        :returns: numpy array, higher means more unusual
        """
        Z = self.prep.transform(X)
        if self.kind in ("isolation_forest", "local_outlier"):
            return -self.model.score_samples(Z)
        if self.kind == "nearest_neighbour":
            return self.model.kneighbors(Z)[0][:, -1]
        rebuilt = self.model.inverse_transform(self.model.transform(Z))
        return ((Z - rebuilt) ** 2).sum(axis=1)
