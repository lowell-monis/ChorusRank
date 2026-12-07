"""
Evaluation measures for a rare positive class.

Positives are well under one percent of accounts, so accuracy is meaningless, a model that calls everyone
negative is over 99 percent accurate. As the anomaly detection lecture's base rate example shows, even a
good detector raises mostly false alarms when the event is rare. So the main measure is precision against
recall. Average precision summarizes the precision-recall curve, and its value for a random ranking is the
positive share. Precision at k is the share of true positives among the k accounts ranked highest, and lift
is that precision divided by the positive share.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def precision_at_k(y: np.ndarray, score: np.ndarray, k: int) -> float:
    """
    Share of positives among the k highest scores.

    :param y: numpy array, 0 or 1
    :param score: numpy array, higher means more suspicious
    :param k: int, number of top accounts
    :returns: float, precision
    """
    top = np.argsort(-score, kind="stable")[:k]
    return float(np.mean(y[top]))


def summary(y: np.ndarray, score: np.ndarray, ks=(50, 100, 200)) -> dict:
    """
    Threshold-free measures of one ranking.

    :param y: numpy array, 0 or 1
    :param score: numpy array, higher means more suspicious
    :param ks: tuple of int, cut-offs for precision at k
    :returns: dict, positives, positive_share, average_precision, roc_auc, precision and lift at each k
    """
    base = float(np.mean(y))
    out = {"accounts": int(len(y)), "positives": int(y.sum()), "positive_share": base,
           "average_precision": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score))}
    for k in ks:
        p = precision_at_k(y, score, k)
        out[f"precision_at_{k}"] = p
        out[f"lift_at_{k}"] = p / base if base else np.nan
    return out


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """
    Score threshold with the highest F1, the balance of precision and recall. Choose it on validation data
    and apply it unchanged to test data.

    :param y: numpy array, 0 or 1
    :param score: numpy array, scores
    :returns: float, threshold
    """
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f1)])


def at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """
    Precision, recall, and F1 when every score at or above the threshold is flagged.

    :param y: numpy array, 0 or 1
    :param score: numpy array, scores
    :param threshold: float, cut-off
    :returns: dict, flagged, precision, recall, f1
    """
    flag = score >= threshold
    tp = float((flag & (y == 1)).sum())
    precision = tp / flag.sum() if flag.sum() else 0.0
    recall = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": int(flag.sum()), "precision": precision, "recall": recall, "f1": f1}


def bootstrap_interval(y: np.ndarray, score: np.ndarray, groups: np.ndarray, n: int = 1000,
                       level: float = 0.95, seed: int = 881) -> tuple[float, float]:
    """
    Confidence interval of average precision from resampling whole campaign groups with replacement, which
    respects that accounts in one group are not independent.

    :param y: numpy array, 0 or 1
    :param score: numpy array, scores
    :param groups: numpy array, group id per account
    :param n: int, number of resamples
    :param level: float, coverage of the interval
    :param seed: int, random seed
    :returns: (float, float), lower and upper bound
    """
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    values = []
    for _ in range(n):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[pick].any():
            values.append(average_precision_score(y[pick], score[pick]))
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
