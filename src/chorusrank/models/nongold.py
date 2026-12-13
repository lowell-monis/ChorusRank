"""
Two ways to turn the signals we already have into a coordination score without any hand label. Both are judged
only against the gold labels, which neither of them sees.

Positive-unlabelled correction (Elkan and Noto 2008). Bluesky's removals are trustworthy positives, but an
account that was not removed is not a trustworthy negative, since Bluesky may not have acted yet. Elkan and
Noto show that if the removed accounts are a random sample of all positives, a classifier g(x) trained to tell
removed from not removed satisfies g(x) = c * p(y = 1 | x), where c is the share of positives that were
removed. c is estimated as the mean of g over held-out removed accounts, which turns g into a probability and
gives an estimate of how many positives exist in all. Their second method also retrains the classifier with
each unlabelled account counted twice, once as positive with weight w(x) and once as negative with weight
1 - w(x), where w(x) = (1 - c) / c * g(x) / (1 - g(x)), which can change the ranking as well.

Weak supervision (Ratner et al. 2017, after Dawid and Skene 1979). Each rule we have becomes a labelling
function that votes coordinated, not coordinated, or abstains on every account. A label model learns how often
each function is right from how the functions agree and disagree with each other, assuming they are
independent given the true label, and returns the probability that each account is coordinated. No label is
used to fit it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .detectors import positive_score, prepared
from .rules import RipperClassifier
from .splits import grouped_folds

ABSTAIN, NEGATIVE, POSITIVE = 0, -1, 1


def unweighted(name: str, params: dict):
    """
    A classifier without class weights. Elkan and Noto's correction needs g(x) to estimate the chance of being
    removed, and class weights would inflate it.

    :param name: str, forest or logistic
    :param params: dict, settings of that classifier
    :returns: estimator, unfitted
    """
    if name == "logistic":
        return prepared(LogisticRegression(C=params.get("C", 1.0), max_iter=2000))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=params.get("min_samples_leaf", 10),
                                  n_jobs=-1, random_state=881)


def elkan_noto(X: pd.DataFrame, s: np.ndarray, groups: np.ndarray, name: str = "forest", params: dict | None = None,
               k: int = 5, holdout_share: float = 0.2, seed: int = 881) -> dict:
    """
    Out-of-fold positive-unlabelled scores for every account. In each fold the classifier is trained on part of
    the training accounts, c is estimated on the removed accounts of the remaining training groups, and the
    held-out fold is scored by the plain classifier, by the corrected probability g / c, and by the classifier
    retrained with Elkan and Noto's weights.

    :param X: DataFrame, features of every account
    :param s: numpy array, 1 when the account was removed, 0 otherwise
    :param groups: numpy array, campaign group of every account
    :param name: str, forest or logistic, fitted without class weights
    :param params: dict or None, classifier settings
    :param k: int, outer folds
    :param holdout_share: float, share of training groups kept aside to estimate c
    :param seed: int, random seed
    :returns: dict, Series g, corrected and weighted per account, and the c estimate per fold
    """
    params = params or {}
    g_out, w_out, cs = np.zeros(len(s)), np.zeros(len(s)), []
    for fit_idx, held_idx in grouped_folds(s, groups, k, seed):
        inner_fit, inner_c = grouped_folds(s[fit_idx], groups[fit_idx], round(1 / holdout_share), seed)[0]
        model = unweighted(name, params).fit(X.iloc[fit_idx[inner_fit]], s[fit_idx[inner_fit]])
        c_idx = fit_idx[inner_c][s[fit_idx[inner_c]] == 1]
        c = float(np.mean(positive_score(model, X.iloc[c_idx]))) if len(c_idx) else np.nan
        cs.append(c)
        g_out[held_idx] = positive_score(model, X.iloc[held_idx])
        Xtr, str_ = X.iloc[fit_idx], s[fit_idx]
        g_tr = np.clip(positive_score(model, Xtr), 1e-6, 1 - 1e-6)
        w = np.clip((1 - c) / c * g_tr / (1 - g_tr), 0, 1) if c and not np.isnan(c) else np.zeros(len(g_tr))
        unl = str_ == 0
        Xw = pd.concat([Xtr, Xtr[unl]], ignore_index=True)
        yw = np.concatenate([str_, np.ones(unl.sum(), int)])
        sw = np.concatenate([np.where(unl, 1 - w, 1.0), w[unl]])
        weighted = unweighted(name, params)
        fit_weighted(weighted, Xw, yw, sw)
        w_out[held_idx] = positive_score(weighted, X.iloc[held_idx])
    c_mean = float(np.nanmean(cs))
    index = X.index
    return {"g": pd.Series(g_out, index=index), "corrected": pd.Series(np.clip(g_out / c_mean, 0, 1), index=index),
            "weighted": pd.Series(w_out, index=index), "c_by_fold": cs, "c": c_mean}


def fit_weighted(model, X: pd.DataFrame, y: np.ndarray, w: np.ndarray):
    """
    Fit a classifier from the registry with sample weights, wherever the weights go in its pipeline.

    :param model: estimator, unfitted
    :param X: DataFrame, features
    :param y: numpy array, labels
    :param w: numpy array, sample weights
    :returns: estimator, fitted
    """
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def ripper_fires(X: pd.DataFrame, s: np.ndarray, groups: np.ndarray, k: int = 5, neg_ratio: int = 5) -> pd.Series:
    """
    Whether any RIPPER rule learned on the removal label fires for each account, each account judged by rules
    learned on the other folds.

    :param X: DataFrame, features
    :param s: numpy array, removal label
    :param groups: numpy array, campaign groups
    :param k: int, folds
    :param neg_ratio: int, negatives kept per positive when RIPPER is trained
    :returns: Series, True where a rule fires
    """
    out = np.zeros(len(s), bool)
    for fit_idx, held_idx in grouped_folds(s, groups, k):
        model = RipperClassifier(neg_ratio=neg_ratio).fit(X.iloc[fit_idx], s[fit_idx])
        out[held_idx] = model.predict(X.iloc[held_idx]) == 1
    return pd.Series(out, index=X.index)


def labelling_functions(labels: pd.DataFrame, features: pd.DataFrame, comparisons: pd.DataFrame,
                        timing: pd.DataFrame, ripper: pd.Series, alpha: float = 0.05,
                        clearly_not: float = 0.5) -> pd.DataFrame:
    """
    The vote of every labelling function on every account, 1 for coordinated, -1 for not coordinated and 0 for
    abstain.

    :param labels: DataFrame, label table indexed by account
    :param features: DataFrame, feature table indexed by account
    :param comparisons: DataFrame, CooRnet and Rodriguez Farres output indexed by account
    :param timing: DataFrame, smallest corrected p-value of each account's near-duplicate clusters
    :param ripper: Series, True where a RIPPER rule fires
    :param alpha: float, largest corrected p-value counted as in sync
    :param clearly_not: float, smallest corrected p-value counted as clearly not in sync
    :returns: DataFrame, one column per labelling function
    """
    idx = features.index
    lab = labels.reindex(idx)
    comp = comparisons.reindex(idx)
    q = timing.reindex(idx)["nd_min_q"]

    def vote(pos, neg=None):
        out = np.where(pos.fillna(False).to_numpy(bool), POSITIVE, ABSTAIN)
        if neg is not None:
            out = np.where(neg.fillna(False).to_numpy(bool) & (out == ABSTAIN), NEGATIVE, out)
        return out

    return pd.DataFrame({
        "removal": vote(lab["y_strict"].eq(1), lab["label_state"].eq("negative")),
        "moderation_label": vote(lab["has_strict_mod_label"].astype("boolean") | lab["has_coord_mod_label"].astype("boolean")),
        "coornet": vote(comp["coornet_links"].notna() | comp["coornet_texts_and_links"].notna()),
        "farres_triad": vote(comp["farres_flag"].astype("boolean")),
        "timing_test": vote(q.le(alpha), q.gt(clearly_not)),
        "near_duplicate": vote(features["s_shared_post_share"].gt(0)),
        "ripper_rules": vote(ripper),
    }, index=idx)


def summarize_functions(L: pd.DataFrame) -> pd.DataFrame:
    """
    Coverage, overlap and conflict of each labelling function, as in Snorkel's summary.

    :param L: DataFrame, votes
    :returns: DataFrame, one row per function
    """
    voted = L.ne(ABSTAIN)
    others = voted.sum(axis=1)
    rows = {}
    for col in L:
        v = voted[col]
        conflict = v & (voted & L.ne(L[col], axis=0)).any(axis=1)
        rows[col] = {"positive_votes": int((L[col] == POSITIVE).sum()), "negative_votes": int((L[col] == NEGATIVE).sum()),
                     "coverage": float(v.mean()), "overlap": float((v & (others > 1)).mean()),
                     "conflict": float(conflict.mean())}
    return pd.DataFrame(rows).T


class LabelModel:
    """
    Dawid and Skene's model for binary labels: each labelling function has its own chance of each vote given the
    true label, the functions are independent given the true label, and the parameters are fitted by expectation
    maximisation from the votes alone.

    :param iterations: int, largest number of expectation maximisation rounds
    :param smoothing: float, pseudo-count added to every vote count, which keeps rare votes from getting zero chance
    :param prior: float or None, share of coordinated accounts, learned when None
    """

    def __init__(self, iterations: int = 200, smoothing: float = 1.0, prior: float | None = None):
        self.iterations, self.smoothing, self.prior = iterations, smoothing, prior

    def fit(self, L: pd.DataFrame) -> "LabelModel":
        """
        Fit the vote chances and the prior.

        :param L: DataFrame, votes of -1, 0 or 1
        :returns: LabelModel, self
        """
        V = L.to_numpy()
        votes = np.array([NEGATIVE, ABSTAIN, POSITIVE])
        onehot = np.stack([(V == v) for v in votes], axis=2).astype(float)
        positive = (V == POSITIVE).sum(1)
        negative = (V == NEGATIVE).sum(1)
        q = np.where(positive > negative, 0.9, np.where(negative > positive, 0.1, 0.5))
        for _ in range(self.iterations):
            pi = self.prior if self.prior is not None else float(np.clip(q.mean(), 1e-6, 1 - 1e-6))
            pos = (onehot * q[:, None, None]).sum(0) + self.smoothing
            neg = (onehot * (1 - q)[:, None, None]).sum(0) + self.smoothing
            self.theta_pos_ = pos / pos.sum(1, keepdims=True)
            self.theta_neg_ = neg / neg.sum(1, keepdims=True)
            self.pi_ = pi
            new = self.predict_proba_array(onehot)
            done = np.max(np.abs(new - q)) < 1e-6
            q = new
            if done:
                break
        self.columns_ = list(L.columns)
        return self

    def predict_proba_array(self, onehot: np.ndarray) -> np.ndarray:
        """
        Probability of coordination from one-hot votes.

        :param onehot: numpy array, accounts by functions by votes
        :returns: numpy array, probability per account
        """
        log_pos = np.log(self.pi_) + (onehot * np.log(self.theta_pos_)[None]).sum((1, 2))
        log_neg = np.log(1 - self.pi_) + (onehot * np.log(self.theta_neg_)[None]).sum((1, 2))
        return 1 / (1 + np.exp(log_neg - log_pos))

    def predict_proba(self, L: pd.DataFrame) -> pd.Series:
        """
        Probability of coordination for each account.

        :param L: DataFrame, votes
        :returns: Series, probability per account
        """
        V = L[self.columns_].to_numpy()
        onehot = np.stack([(V == v) for v in (NEGATIVE, ABSTAIN, POSITIVE)], axis=2).astype(float)
        return pd.Series(self.predict_proba_array(onehot), index=L.index)

    def accuracies(self) -> pd.DataFrame:
        """
        Learned chance of each vote given each true label, per function.

        :returns: DataFrame, one row per function
        """
        return pd.DataFrame({"positive_vote_if_coordinated": self.theta_pos_[:, 2],
                             "positive_vote_if_not": self.theta_neg_[:, 2],
                             "negative_vote_if_coordinated": self.theta_pos_[:, 0],
                             "negative_vote_if_not": self.theta_neg_[:, 0]}, index=self.columns_)
