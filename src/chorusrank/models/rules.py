"""
RIPPER, a rule learner from the rule-based classifier lecture (Cohen 1995).

RIPPER learns an ordered list of if-then rules for the positive class. Each rule is grown one condition at
a time to gain the most information in the FOIL sense, then pruned on a held-out part of the training data,
and rules are added until the description length of the rule set stops improving. An account is flagged
when any rule fires. The rules can be read directly, which is why the prototype uses them as explanations.

The wittgenstein package does the learning. Numeric features are cut into bins before learning, so every
condition is a range of one feature. It has no class weights, so negatives are undersampled inside each
training set instead, the rate being a setting chosen on validation folds like any other.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pandas as pd
import wittgenstein as lw
import yaml
from sklearn.base import BaseEstimator, ClassifierMixin

from chorusrank.paths import ROOT

LOG_NOTE = re.compile(r",? as log\(1 \+ (\w+)\)")


class RipperClassifier(ClassifierMixin, BaseEstimator):
    """
    RIPPER with the fit and predict_proba interface of the other classifiers.

    :param neg_ratio: float, negatives kept per positive when training, None keeps all
    :param k: int, optimisation passes over the rule set
    :param bins: int, bins per numeric feature
    :param max_rules: int or None, largest number of rules
    :param random_state: int, seed for undersampling and the pruning split
    """

    def __init__(self, neg_ratio: float | None = 10, k: int = 2, bins: int = 10, max_rules: int | None = None,
                 random_state: int = 881):
        self.neg_ratio, self.k, self.bins, self.max_rules, self.random_state = neg_ratio, k, bins, max_rules, random_state

    def _filled(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(X, copy=True).astype(float).fillna(self.medians_)

    def fit(self, X: pd.DataFrame, y) -> "RipperClassifier":
        """
        Learn rules for the positive class. Missing values are filled with training medians.

        :param X: DataFrame, features
        :param y: array, 0 or 1 targets
        :returns: RipperClassifier, self
        """
        X = pd.DataFrame(X)
        y = np.asarray(y).astype(int)
        self.columns_ = list(X.columns)
        self.classes_ = np.array([0, 1])
        self.medians_ = X.astype(float).median()
        keep = np.arange(len(y))
        if self.neg_ratio is not None:
            pos, neg = keep[y == 1], keep[y == 0]
            n = min(len(neg), int(math.ceil(self.neg_ratio * max(len(pos), 1))))
            neg = np.random.default_rng(self.random_state).choice(neg, n, replace=False)
            keep = np.sort(np.concatenate([pos, neg]))
        data = self._filled(X.iloc[keep]).reset_index(drop=True).assign(_y=y[keep])
        self.model_ = lw.RIPPER(k=self.k, n_discretize_bins=self.bins, max_rules=self.max_rules,
                                random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(data, class_feat="_y", pos_class=1)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Share of training positives among the training accounts covered by the first rule that fires, as
        wittgenstein estimates it, so accounts covered by stronger rules score higher.

        :param X: DataFrame, features
        :returns: numpy array, two columns, probability of 0 and of 1
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(self.model_.predict_proba(self._filled(pd.DataFrame(X)[self.columns_])))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        1 when any rule fires.

        :param X: DataFrame, features
        :returns: numpy array, 0 or 1
        """
        return np.asarray(self.model_.predict(self._filled(pd.DataFrame(X)[self.columns_]))).astype(int)

    @property
    def rules(self) -> list:
        """
        The learned rules, each a list of (feature, range) conditions that must all hold.

        :returns: list of list of (str, str)
        """
        return [[(c.feature, str(c.val)) for c in rule.conds] for rule in self.model_.ruleset_.rules]


def descriptions() -> dict:
    """
    Plain descriptions of every feature, from the data dictionary.

    :returns: dict of str to str, feature name to description
    """
    data = yaml.safe_load((ROOT / "config" / "data_dictionary.yaml").read_text(encoding="utf-8"))
    return {k: v for k, v in data["columns"].items() if isinstance(v, str)}


def _number(text: str, logged: bool) -> str:
    value = float(text)
    if logged:
        value = math.expm1(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def condition_in_words(feature: str, value: str, words: dict) -> str:
    """
    One condition as a phrase. Features stored as log(1 + count) are turned back into counts.

    :param feature: str, feature name
    :param value: str, range as wittgenstein writes it, such as <0.3, >5, 0.1-0.4 or a single value
    :param words: dict, feature descriptions
    :returns: str, phrase such as "followers is below 12"
    """
    text = words.get(feature, feature).split(". ")[0].rstrip(".")
    if text.startswith("1 when "):
        fact = text[len("1 when "):].split(",")[0]
        return fact if float(value) >= 0.5 else f"it is not the case that {fact}"
    if len(text) > 1 and text[1].islower():
        text = text[0].lower() + text[1:]
    logged = bool(LOG_NOTE.search(text))
    text = LOG_NOTE.sub("", text)
    number = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
    if m := re.fullmatch(rf"<({number})", value):
        return f"{text} is below {_number(m[1], logged)}"
    if m := re.fullmatch(rf">({number})", value):
        return f"{text} is above {_number(m[1], logged)}"
    if m := re.fullmatch(rf"({number}) ?- ?({number})", value):
        return f"{text} is between {_number(m[1], logged)} and {_number(m[2], logged)}"
    return f"{text} is {value}"


def rules_in_words(model, words: dict | None = None) -> list[str]:
    """
    Every learned rule as a sentence.

    :param model: RipperClassifier or list, fitted model, or its rules as lists of (feature, range) pairs
    :param words: dict or None, feature descriptions, read from the data dictionary when None
    :returns: list of str, one sentence per rule
    """
    words = descriptions() if words is None else words
    rules = model.rules if isinstance(model, RipperClassifier) else model
    return ["Flag the account when " + ", and ".join(condition_in_words(f, v, words) for f, v in rule) + "."
            for rule in rules]
