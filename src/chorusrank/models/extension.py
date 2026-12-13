"""
Extending the human gold labels to every account.

Each model's score is calibrated on the gold accounts, turning a ranking into a probability of coordination
(Platt 1999, Zadrozny and Elkan 2002). A logistic regression with an L2 penalty then combines the calibrated
probabilities into one probability per account (stacking, Wolpert 1992). Both steps are fitted out of fold:
the gold accounts are split into folds by campaign group, and each gold account gets its probability from
calibrations and a combiner fitted on the other folds only. Accounts outside the gold set get the mean of the
fold models. The strength of the combiner's penalty is chosen inside each training fold by inner folds of
whole groups, so it is never tuned on the accounts it predicts. Every fit weights a gold account by the inverse of its inclusion probability, so the results
describe the population rather than the sample.

The folds depend only on the groups and a seed, never on the labels. Flipping one gold label therefore
cannot move any account to another fold, and cannot change that account's own probability or the
probability of any account in its group. tests/test_stacking.py checks this.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score


C_GRID = [1.0, 0.1, 0.01]


def label_free_folds(groups: pd.Series, k: int = 5, seed: int = 881) -> pd.Series:
    """
    Fold number per account, with whole groups per fold, chosen from the groups alone.

    :param groups: Series, campaign group per account
    :param k: int, number of folds
    :param seed: int, shuffling seed
    :returns: Series, fold number from 0 to k minus 1, same index as groups
    """
    names = np.array(sorted(groups.astype(str).unique()))
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[i]: n % k for n, i in enumerate(order)}
    return groups.astype(str).map(fold_of)


class Calibrator:
    """
    A map from one model's score to a probability of coordination, fitted on weighted gold accounts.

    :param method: str, platt for a logistic curve, isotonic for an increasing step function
    """

    def __init__(self, method: str = "platt"):
        self.method = method

    def fit(self, score: np.ndarray, y: np.ndarray, w: np.ndarray) -> "Calibrator":
        """
        Fit the map.

        :param score: numpy array, model score per gold account
        :param y: numpy array, 1 when the account was judged coordinated
        :param w: numpy array, weight per account
        :returns: Calibrator, self
        """
        self.base_ = float(np.average(y, weights=w))
        self.single_ = len(np.unique(y)) < 2 or np.ptp(score) == 0
        if self.single_:
            return self
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, y, sample_weight=w)
        else:
            self.mean_, self.scale_ = score.mean(), score.std() or 1.0
            z = ((score - self.mean_) / self.scale_).reshape(-1, 1)
            self.model_ = LogisticRegression(C=1.0).fit(z, y, sample_weight=w)
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        """
        Probability of coordination for each score.

        :param score: numpy array, model scores
        :returns: numpy array, probabilities
        """
        if self.single_:
            return np.full(len(score), self.base_)
        if self.method == "isotonic":
            return self.model_.predict(score)
        z = ((score - self.mean_) / self.scale_).reshape(-1, 1)
        return self.model_.predict_proba(z)[:, 1]


def weighted_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted mean squared gap between probability and outcome, lower is better.

    :param y: numpy array, outcomes
    :param p: numpy array, probabilities
    :param w: numpy array, weights
    :returns: float, Brier score
    """
    return float(np.average((p - y) ** 2, weights=w))


def weighted_f1_threshold(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """
    The cut-off on the probability with the highest weighted F1.

    :param y: numpy array, outcomes
    :param p: numpy array, probabilities
    :param w: numpy array, weights
    :returns: float, cut-off, an account is coordinated when its probability is at least this
    """
    best = (-1.0, 0.5)
    for t in np.unique(p):
        flag = p >= t
        tp = w[flag & (y == 1)].sum()
        precision = tp / w[flag].sum() if flag.any() else 0.0
        recall = tp / w[y == 1].sum() if (y == 1).any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def agreement(y: np.ndarray, flag: np.ndarray, w: np.ndarray, n_boot: int = 1000, seed: int = 881) -> dict:
    """
    Weighted agreement of yes or no flags with gold labels, with bootstrap intervals over accounts.

    :param y: numpy array, gold labels
    :param flag: numpy array, 1 when flagged
    :param w: numpy array, weights
    :param n_boot: int, bootstrap draws
    :param seed: int, random seed
    :returns: dict, kappa, precision and recall with intervals
    """
    def measures(yy, ff, ww):
        tp = ww[(ff == 1) & (yy == 1)].sum()
        flagged, positive = ww[ff == 1].sum(), ww[yy == 1].sum()
        kappa = cohen_kappa_score(yy, ff, sample_weight=ww) if len(np.unique(yy)) > 1 or len(np.unique(ff)) > 1 else np.nan
        return {"kappa": kappa, "precision": tp / flagged if flagged else np.nan,
                "recall": tp / positive if positive else np.nan}

    out = measures(y, flag, w)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        draws.append(measures(y[i], flag[i], w[i]))
    for name in list(out):
        values = np.array([d[name] for d in draws], dtype=float)
        values = values[~np.isnan(values)]
        out[f"{name}_interval"] = [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] if len(values) else None
    out.update(accounts=int(len(y)), gold_positive=int(y.sum()), flagged=int(flag.sum()))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


@dataclass
class Extension:
    """
    Calibration of every model and the combiner, fitted out of fold on the gold accounts.

    :param method: str, calibration method, platt or isotonic
    :param k: int, number of folds
    :param seed: int, fold seed
    :param C: float or None, inverse strength of the combiner's L2 penalty, chosen inside each training fold
        from C_GRID by inner grouped folds when None
    """

    method: str = "platt"
    k: int = 5
    seed: int = 881
    C: float | None = None
    calibrated_oof: pd.DataFrame = field(default=None, repr=False)
    oof: pd.Series = field(default=None, repr=False)
    probability: pd.Series = field(default=None, repr=False)
    threshold: float = 0.5
    fold_thresholds: list = field(default_factory=list)
    chosen_C: list = field(default_factory=list)
    report: dict = field(default_factory=dict)

    def _fit_fold(self, S: pd.DataFrame, y: np.ndarray, w: np.ndarray, C: float | None = None,
                  groups: pd.Series | None = None):
        """
        Calibrations and combiner fitted on one set of gold accounts. When no penalty is given, it is chosen
        by the lowest weighted Brier score over inner folds of these accounts, so the accounts being predicted
        never influence the choice.

        :param S: DataFrame, model scores of the training gold accounts
        :param y: numpy array, gold labels
        :param w: numpy array, weights
        :param C: float or None, combiner penalty, chosen by inner folds when None
        :param groups: Series or None, campaign group of each training gold account, needed when C is None
        :returns: (dict, object), calibrator per model and the combiner
        """
        if C is None:
            C = self._choose_C(S, y, w, groups)
            self.chosen_C.append(C)
        cals = {m: Calibrator(self.method).fit(S[m].to_numpy(float), y, w) for m in S.columns}
        P = np.column_stack([cals[m].predict(S[m].to_numpy(float)) for m in S.columns])
        if len(np.unique(y)) < 2:
            combiner = float(np.average(y, weights=w))
        else:
            combiner = LogisticRegression(C=C, max_iter=2000).fit(P, y, sample_weight=w)
        return cals, combiner

    def _choose_C(self, S: pd.DataFrame, y: np.ndarray, w: np.ndarray, groups: pd.Series, k: int = 3) -> float:
        """
        The combiner penalty with the lowest weighted Brier score over inner folds of whole groups.

        :param S: DataFrame, model scores of the training gold accounts
        :param y: numpy array, gold labels
        :param w: numpy array, weights
        :param groups: Series, campaign group of each account
        :param k: int, inner folds
        :returns: float, chosen penalty
        """
        inner = label_free_folds(groups, k, self.seed + 1).to_numpy()
        best = (np.inf, C_GRID[0])
        for C in C_GRID:
            p = np.zeros(len(y))
            for f in np.unique(inner):
                held = inner == f
                cals, combiner = self._fit_fold(S[~held], y[~held], w[~held], C=C)
                p[held] = self._apply(cals, combiner, S[held])[1]
            brier = weighted_brier(y, p, w)
            if brier < best[0]:
                best = (brier, C)
        return best[1]

    @staticmethod
    def _apply(cals: dict, combiner, S: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Calibrated probabilities per model and the combined probability.

        :param cals: dict, calibrator per model
        :param combiner: LogisticRegression or float, combiner or a constant when one class was seen
        :param S: DataFrame, model scores
        :returns: (numpy array, numpy array), calibrated matrix and combined probability
        """
        P = np.column_stack([cals[m].predict(S[m].to_numpy(float)) for m in S.columns])
        combined = np.full(len(S), combiner) if isinstance(combiner, float) else combiner.predict_proba(P)[:, 1]
        return P, combined

    def fit(self, scores: pd.DataFrame, gold: pd.Series, weight: pd.Series, groups: pd.Series) -> "Extension":
        """
        Fit out of fold and give every account a combined probability.

        :param scores: DataFrame, one column per model, every account, no missing values
        :param gold: Series, 1 or 0 for each gold account, indexed like scores
        :param weight: Series, weight of each gold account
        :param groups: Series, campaign group of every account
        :returns: Extension, self
        """
        gold = gold.astype(int)
        folds = label_free_folds(groups.reindex(gold.index), self.k, self.seed)
        S = scores.reindex(gold.index)
        y, w = gold.to_numpy(), weight.reindex(gold.index).to_numpy(float)
        calibrated = np.zeros(S.shape)
        oof = np.zeros(len(gold))
        others = scores.index.difference(gold.index)
        population = np.zeros(len(others))
        self.fold_thresholds, self.chosen_C = [], []
        gold_groups = groups.reindex(gold.index).astype(str)
        for f in range(self.k):
            held = (folds == f).to_numpy()
            if not held.any():
                continue
            cals, combiner = self._fit_fold(S[~held], y[~held], w[~held], self.C, gold_groups[~held])
            calibrated[held], oof[held] = self._apply(cals, combiner, S[held])
            _, inside = self._apply(cals, combiner, S[~held])
            self.fold_thresholds.append(weighted_f1_threshold(y[~held], inside, w[~held]))
            population += self._apply(cals, combiner, scores.loc[others])[1]
        population /= folds.nunique()
        self.calibrated_oof = pd.DataFrame(calibrated, index=gold.index, columns=scores.columns)
        self.oof = pd.Series(oof, index=gold.index)
        self.probability = pd.concat([self.oof, pd.Series(population, index=others)]).reindex(scores.index)
        self.threshold = weighted_f1_threshold(y, oof, w)
        held_flag = np.zeros(len(y), int)
        for f, t in zip(sorted(folds.unique()), self.fold_thresholds):
            held = (folds == f).to_numpy()
            held_flag[held] = oof[held] >= t
        self.report = {
            "gold_accounts": int(len(y)), "gold_coordinated": int(y.sum()), "folds": int(folds.nunique()),
            "calibration_method": self.method,
            "combiner_penalty_by_fold": self.C if self.C is not None else self.chosen_C,
            "brier_by_model": {m: weighted_brier(y, calibrated[:, i], w) for i, m in enumerate(scores.columns)},
            "brier_combined": weighted_brier(y, oof, w),
            "brier_base_rate_only": weighted_brier(y, np.full(len(y), np.average(y, weights=w)), w),
            "threshold": self.threshold, "fold_thresholds": self.fold_thresholds,
            "held_out_agreement": agreement(y, held_flag, w),
        }
        return self

    def extended_labels(self, gold: pd.Series) -> pd.Series:
        """
        The extended label, 1 when the combined probability reaches the cut-off, with gold accounts keeping
        their human label.

        :param gold: Series, human labels of gold accounts
        :returns: Series, 0 or 1 for every account
        """
        out = (self.probability >= self.threshold).astype(int)
        out.loc[gold.index] = gold.astype(int)
        return out

    def review_list(self, exclude, size: int = 50, low: float = 0.25, high: float = 0.75) -> pd.DataFrame:
        """
        Accounts whose combined probability is closest to one half, for human review. This is uncertainty
        sampling (Settles 2009). The selection is not random, so these accounts form their own stratum and are
        never used in weighted population estimates.

        :param exclude: iterable, accounts already in the gold set
        :param size: int, accounts in one review batch
        :param low: float, lower edge of the uncertain band
        :param high: float, upper edge of the uncertain band
        :returns: DataFrame, account, probability and distance from one half, closest first
        """
        p = self.probability.drop(index=list(exclude), errors="ignore")
        out = pd.DataFrame({"probability": p, "distance_from_half": (p - 0.5).abs()})
        out = out.sort_values("distance_from_half").head(size)
        self.report["review_band"] = {"low": low, "high": high, "accounts_in_band": int(p.between(low, high).sum()),
                                      "review_batch_size": int(len(out))}
        return out


def stacked_feature(probability: pd.Series, target: str) -> pd.Series:
    """
    The combined probability as an input feature, allowed only when the target is the human gold label.
    The extended label is this probability cut at a threshold, so using it to predict the extended label would
    be circular.

    :param probability: Series, out-of-fold combined probability
    :param target: str, gold or extended
    :returns: Series, the feature
    """
    if target != "gold":
        raise ValueError("the combined probability may be a feature only when the target is the human gold label")
    return probability.rename("x_combined_probability")
