"""
Published coordination detectors, reimplemented to compare with ChorusRank on the same snapshot.

CooRnet (Giglietto et al. 2020) flags accounts that share the same link within a coordination interval more often
than most pairs do. The interval and the repetition threshold are both estimated from the data, following the
package's R source (estimate_coord_interval, get_coord_shares and build_coord_graph, version of August 2024).

The Rodriguez Farres et al. (2025) rule flags three accounts that all shared the same four items inside one
20-minute window, then scores each flagged group with a two-component mixture model of share delays, one
component for coordinated and one for organic sharing. The paper fits the mixture in Stan. Here the posterior of
the mixing weight is computed on a grid, with the per-item means and spreads integrated out by importance
sampling, using the paper's likelihood and priors.

SybilHunter (Mao et al. 2022) trains a user classifier and a user pair classifier, keeps only strong links of the
social graph (pairs with at least one common neighbour), weights each link by the pair classifier, and spreads the
user classifier's trust over the weighted graph for about log n steps. Accounts with low final trust are sybils.
Only scipy, numpy, pandas and scikit-learn are used.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def coord_interval(shares: pd.DataFrame, q: float = 0.1, p: float = 0.5) -> float:
    """
    CooRnet's coordination interval. Among links shared more than once, take the quickest q share by the delay
    of their second share. For each of those links, measure the time from the first share until more than p of
    its shares have happened. The interval is the median of those times, and at least one second.

    :param shares: DataFrame, did, item and ts in seconds, one row per share
    :param q: float, share of quickest links kept
    :param p: float, share of a link's shares that must be reached
    :returns: float, coordination interval in seconds
    """
    s = shares.dropna(subset=["ts"])
    s = s[s.groupby("item")["item"].transform("size") > 1].sort_values(["item", "ts"])
    first = s.groupby("item")["ts"].transform("min")
    s = s.assign(sec=s["ts"] - first, rank=s.groupby("item").cumcount() + 1,
                 n=s.groupby("item")["item"].transform("size"))
    second = s.loc[s["rank"] == 2].set_index("item")["sec"]
    quick = second.index[second <= np.quantile(second.to_numpy(), q)]
    s = s[s["item"].isin(quick) & (s["rank"] / s["n"] > p)]
    interval = float(np.quantile(s.groupby("item")["sec"].min().to_numpy(), 0.5))
    return max(interval, 1.0)


def coord_shares(shares: pd.DataFrame, interval: float) -> pd.DataFrame:
    """
    Shares that fall in the same fixed time bin as another share of the same link. Bins are interval seconds
    wide and start at the link's first share, as in CooRnet.

    :param shares: DataFrame, did, item and ts in seconds
    :param interval: float, bin width in seconds
    :returns: DataFrame, the coordinated shares with did, item, ts
    """
    s = shares.dropna(subset=["ts"])
    s = s[s.groupby("item")["did"].transform("nunique") > 1]
    s = s.assign(bin=((s["ts"] - s.groupby("item")["ts"].transform("min")) // interval).astype("int64"))
    s = s[s.groupby(["item", "bin"])["bin"].transform("size") > 1]
    return s[["did", "item", "ts"]].reset_index(drop=True)


def coord_network(coshares: pd.DataFrame, percentile: float = 0.9) -> pd.DataFrame:
    """
    CooRnet's highly connected network. Two accounts are linked with weight equal to the number of distinct links
    both shared in a coordinated way, and only links at or above the given percentile of all weights are kept.

    :param coshares: DataFrame, coordinated shares from coord_shares
    :param percentile: float, percentile of edge weights an edge must reach
    :returns: DataFrame, a, b, weight for the kept edges
    """
    pairs = defaultdict(int)
    for _, accounts in coshares.groupby("item")["did"]:
        for a, b in combinations(sorted(set(accounts)), 2):
            pairs[(a, b)] += 1
    if not pairs:
        return pd.DataFrame(columns=["a", "b", "weight"])
    edges = pd.DataFrame([(a, b, w) for (a, b), w in pairs.items()], columns=["a", "b", "weight"])
    return edges[edges["weight"] >= np.quantile(edges["weight"].to_numpy(), percentile)].reset_index(drop=True)


def components(edges: pd.DataFrame) -> pd.Series:
    """
    Connected component of every account in an edge table.

    :param edges: DataFrame, a and b
    :returns: Series, component number indexed by did
    """
    nodes = pd.Index(pd.unique(edges[["a", "b"]].to_numpy().ravel()))
    idx = pd.Series(np.arange(len(nodes)), index=nodes)
    m = sp.coo_matrix((np.ones(len(edges)), (edges["a"].map(idx), edges["b"].map(idx))), shape=(len(nodes),) * 2)
    _, labels = sp.csgraph.connected_components(m, directed=False)
    return pd.Series(labels, index=nodes, name="component")


def synchronized_triads(items: pd.DataFrame, window: float = 1200, min_items: int = 4) -> pd.DataFrame:
    """
    Rodriguez Farres et al. detection rule. Three accounts form a group when there is a window of the given
    length in which all three shared each of at least min_items common items. Every window that starts at a
    share is checked, which covers every possible window.

    :param items: DataFrame, did, item and ts in seconds
    :param window: float, window length in seconds
    :param min_items: int, fewest common items
    :returns: DataFrame, a, b, c and the number of common items for each group found
    """
    s = items.dropna(subset=["ts"])
    s = s[s.groupby("item")["did"].transform("nunique") >= 3].sort_values("ts").reset_index(drop=True)
    ts, dids, its = s["ts"].to_numpy(), s["did"].to_numpy(), s["item"].to_numpy()
    found, seen, end = {}, set(), 0
    for start in range(len(s)):
        while end < len(s) and ts[end] <= ts[start] + window:
            end += 1
        key = (start, end) if end - start >= 3 * min_items else None
        if key is None:
            continue
        by_account = defaultdict(set)
        for d, i in zip(dids[start:end], its[start:end]):
            by_account[d].add(i)
        frozen = frozenset((d, frozenset(v)) for d, v in by_account.items() if len(v) >= min_items)
        if len(frozen) < 3 or frozen in seen:
            continue
        seen.add(frozen)
        accounts = sorted(d for d, _ in frozen)
        sets = {d: by_account[d] for d in accounts}
        for a, b in combinations(accounts, 2):
            ab = sets[a] & sets[b]
            if len(ab) < min_items:
                continue
            for c in accounts:
                if c > b and len(ab & sets[c]) >= min_items:
                    found[(a, b, c)] = max(found.get((a, b, c), 0), len(ab & sets[c]))
    return pd.DataFrame([(*k, v) for k, v in found.items()], columns=["a", "b", "c", "common_items"])


PRIORS = {"mu": (12.17, 1.17), "sigma_coord": (6.0, 1.0), "sigma_organic": (13.23, 1.18)}


def coordination_posterior(delays: np.ndarray, draws: int = 4000, grid: int = 101, seed: int = 881) -> np.ndarray:
    """
    Posterior of the mixing weight pi in the Rodriguez Farres et al. mixture. Each delay y[n, p], the time
    from item n's first share to account p's share, follows pi N(mu_c[n], sd_c[n]) + (1 - pi) N(mu_o[n], sd_o[n]),
    with the paper's log-normal priors on the means and spreads and a flat prior on pi. The means are sampled
    from a normal centred on the item's mean delay and reweighted to the prior, which keeps the integral
    stable when the coordinated spread is small.

    :param delays: numpy array, items by accounts, delays in seconds
    :param draws: int, importance samples per item
    :param grid: int, grid points for pi between 0 and 1
    :param seed: int, random seed
    :returns: numpy array, posterior probability of each grid value of pi, grid from 0 to 1
    """
    rng = np.random.default_rng(seed)
    pis = np.linspace(0, 1, grid)
    log_post = np.zeros(grid)

    def lognormal_logpdf(x, m, s):
        return -np.log(x * s * math.sqrt(2 * math.pi)) - (np.log(x) - m) ** 2 / (2 * s * s)

    def normal_logpdf(y, m, s):
        return -np.log(s * math.sqrt(2 * math.pi)) - (y - m) ** 2 / (2 * s * s)

    for y in np.asarray(delays, dtype=float):
        y = np.maximum(y, 1.0)
        centre, spread = y.mean(), max(y.std(), 60.0) * 3
        mu = np.abs(rng.normal(centre, spread, size=(2, draws))) + 1e-6
        log_q = normal_logpdf(mu, centre, spread).sum(axis=0)
        log_prior_mu = lognormal_logpdf(mu, *PRIORS["mu"]).sum(axis=0)
        sd_c = rng.lognormal(*PRIORS["sigma_coord"], size=draws)
        sd_o = rng.lognormal(*PRIORS["sigma_organic"], size=draws)
        lc = normal_logpdf(y[:, None], mu[0], sd_c)
        lo = normal_logpdf(y[:, None], mu[1], sd_o)
        mix = np.logaddexp(np.log(np.clip(pis, 1e-12, 1))[:, None, None] + lc[None],
                           np.log(np.clip(1 - pis, 1e-12, 1))[:, None, None] + lo[None]).sum(axis=1)
        log_post += logsumexp(mix + (log_prior_mu - log_q)[None], axis=1) - math.log(draws)
    post = np.exp(log_post - log_post.max())
    return post / post.sum()


def user_features(posts: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """
    SybilHunter's user features that the snapshot supports. R is followees over followers, H the entropy of the
    account's daily activity normalised by the log of the number of days, F_t the number of forwarded records
    (reposts and quotes) and F_a forwarded records per day with forwarding. Accounts whose profile could not be
    loaded get the median R. The accepted request ratios need
    the follow lists, which the collection did not store, so they are left out.

    :param posts: DataFrame, did, ts as datetime, and is_forward
    :param profile: DataFrame, p_followers and p_follows indexed by did
    :returns: DataFrame, R, H, F_t, F_a indexed by did
    """
    p = posts.dropna(subset=["ts"]).assign(day=lambda d: d["ts"].dt.floor("D"))
    span = max((p["day"].max() - p["day"].min()).days + 1, 2)
    per_day = p.groupby(["did", "day"]).size()
    share = per_day / per_day.groupby(level="did").transform("sum")
    entropy = -(share * np.log(share)).groupby(level="did").sum() / math.log(span)
    fwd = p[p["is_forward"]]
    out = pd.DataFrame(index=profile.index)
    ratio = profile["p_follows"] / profile["p_followers"].clip(lower=1)
    out["R"] = ratio.fillna(ratio.median())
    out["H"] = entropy.reindex(out.index).fillna(0.0)
    out["F_t"] = fwd.groupby("did").size().reindex(out.index).fillna(0.0)
    out["F_a"] = (out["F_t"] / fwd.groupby("did")["day"].nunique().reindex(out.index)).fillna(0.0)
    return out


def pair_features(edges: pd.DataFrame, targets: pd.DataFrame, shared: pd.DataFrame) -> pd.DataFrame:
    """
    SybilHunter's pair features for every edge. CU counts accounts both endpoints mention, reply to, quote or
    repost, the closest stand-in for common followees. CM counts items both shared, near-duplicate texts and
    links, the stand-in for the same forwarded messages.

    :param edges: DataFrame, a and b
    :param targets: DataFrame, did and item, the accounts each account interacts with
    :param shared: DataFrame, did and item, the texts and links each account shared
    :returns: DataFrame, a, b, CU, CM
    """
    tgt = targets.groupby("did")["item"].agg(set)
    shr = shared.groupby("did")["item"].agg(set)
    empty = set()
    cu = [len(tgt.get(a, empty) & tgt.get(b, empty)) for a, b in zip(edges["a"], edges["b"])]
    cm = [len(shr.get(a, empty) & shr.get(b, empty)) for a, b in zip(edges["a"], edges["b"])]
    return edges[["a", "b"]].assign(CU=cu, CM=cm).reset_index(drop=True)


def strong_edges(edges: pd.DataFrame, k: int = 1) -> pd.DataFrame:
    """
    SybilHunter's k-strong link graph, the edges whose endpoints have at least k common neighbours.

    :param edges: DataFrame, a and b
    :param k: int, fewest common neighbours
    :returns: DataFrame, the kept edges
    """
    nbrs = defaultdict(set)
    for a, b in zip(edges["a"], edges["b"]):
        nbrs[a].add(b)
        nbrs[b].add(a)
    keep = [len(nbrs[a] & nbrs[b]) >= k for a, b in zip(edges["a"], edges["b"])]
    return edges[np.array(keep, dtype=bool)].reset_index(drop=True)


def trust_walk(accounts: pd.Index, edges: pd.DataFrame, start: pd.Series, steps: int | None = None) -> pd.Series:
    """
    SybilHunter's trust propagation. Each step sets an account's trust to the sum over its neighbours of their
    trust times the edge weight divided by the account's total edge weight. Isolated accounts keep their start.

    :param accounts: Index, every account to score
    :param edges: DataFrame, a, b, weight
    :param start: Series, starting trust per account, the user classifier's benign probability
    :param steps: int or None, number of steps, ceil of log n when None
    :returns: Series, final trust per account
    """
    idx = pd.Series(np.arange(len(accounts)), index=accounts)
    e = edges[edges["a"].isin(accounts) & edges["b"].isin(accounts)]
    rows = np.r_[e["a"].map(idx), e["b"].map(idx)]
    cols = np.r_[e["b"].map(idx), e["a"].map(idx)]
    w = np.r_[e["weight"], e["weight"]].astype(float)
    W = sp.csr_matrix((w, (rows, cols)), shape=(len(accounts),) * 2)
    total = np.asarray(W.sum(axis=1)).ravel()
    P = sp.diags(np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)) @ W
    s0 = start.reindex(accounts).fillna(0.5).to_numpy(dtype=float)
    s = s0.copy()
    for _ in range(steps or math.ceil(math.log(len(accounts)))):
        s = np.where(total > 0, P @ s, s0)
    return pd.Series(s, index=accounts, name="trust")


def balanced_sample(y: np.ndarray, per_class: int, seed: int = 881) -> np.ndarray:
    """
    Positions of up to per_class random rows from each class, as SybilHunter samples its training data.

    :param y: numpy array, 0 or 1 labels
    :param per_class: int, rows drawn from each class
    :param seed: int, random seed
    :returns: numpy array, chosen positions
    """
    rng = np.random.default_rng(seed)
    out = [rng.choice(np.flatnonzero(y == c), min(per_class, int((y == c).sum())), replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(out))


def sybilhunter(users: pd.DataFrame, pairs: pd.DataFrame, labels: pd.Series, train: pd.Index,
                per_class: int = 1000, seed: int = 881) -> pd.DataFrame:
    """
    Full SybilHunter. A support vector machine on the user features gives each account's credibility S1, the
    probability it is benign. A logistic regression on the pair features gives each edge's credibility S2,
    the probability both endpoints share a label. Only the training accounts' labels are used to fit both. The
    edges are cut to the 1-strong link graph, weighted by S2, and S1 is propagated over them.

    :param users: DataFrame, user features indexed by did, every account to score
    :param pairs: DataFrame, a, b and pair features for every social graph edge
    :param labels: Series, 1 for a sybil, 0 for benign, indexed by did
    :param train: Index, accounts whose labels may be used
    :param per_class: int, training rows drawn from each class for both classifiers
    :param seed: int, random seed
    :returns: DataFrame, S1, trust and sybil score (1 minus trust) indexed by did
    """
    tr = users.index.intersection(train)
    benign = 1 - labels.reindex(tr).to_numpy()
    pick = balanced_sample(benign, per_class, seed)
    c1 = make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed))
    c1.fit(users.loc[tr[pick]], benign[pick])
    s1 = pd.Series(c1.predict_proba(users)[:, 1], index=users.index)

    strong = strong_edges(pairs)
    known = strong["a"].isin(tr) & strong["b"].isin(tr)
    same = (labels.reindex(strong.loc[known, "a"]).to_numpy() == labels.reindex(strong.loc[known, "b"]).to_numpy())
    feats = ["CU", "CM"]
    pair_y = same.astype(int)
    pick = balanced_sample(pair_y, per_class, seed) if len(np.unique(pair_y)) == 2 else np.arange(len(pair_y))
    if len(np.unique(pair_y[pick])) == 2:
        c2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        c2.fit(strong.loc[known, feats].to_numpy()[pick], pair_y[pick])
        strong = strong.assign(weight=c2.predict_proba(strong[feats].to_numpy())[:, 1])
    else:
        strong = strong.assign(weight=1.0)
    trust = trust_walk(users.index, strong, s1)
    return pd.DataFrame({"S1": s1, "trust": trust, "sybil_score": 1 - trust})
