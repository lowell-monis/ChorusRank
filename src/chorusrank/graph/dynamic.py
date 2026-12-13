"""
The co-activity graph cut into time slices, with communities followed from one slice to the next.

Each slice gets its own graph, built by the same rules as the static graph from only the posts made in that slice,
with every shared link and target weighted by its rarity over the whole snapshot so a weight means the same in
every slice. Louvain is run on each slice graph and communities of three or more accounts are kept.

Communities are followed through time by the event-based method of Greene, Doyle and Cunningham (2010). A dynamic
community is a chain of slice communities judged to be the same group at different times, represented by its
latest member, its front. A slice community joins a dynamic community when the Jaccard similarity of their
accounts (accounts in both over accounts in either) is at least theta. One slice community matching several
dynamic communities is a merge, several slice communities matching one dynamic community is a split, a dynamic
community with no match in two slices in a row has died, and a slice community with no match is a birth. A
continuation whose size changes by more than a quarter is a growth or a contraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .coactivity import ITEM_KINDS, idf_weights, louvain_on_edges, sync_pairs


def daily_slices(start: str, end: str) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """
    One slice per day in Coordinated Universal Time, with everything before the first day as one earlier slice.

    :param start: str, first day
    :param end: str, last day, which also takes everything after it
    :returns: list of (str, Timestamp, Timestamp), name, start and end of each slice
    """
    days = pd.date_range(start, end, freq="D", tz="UTC")
    out = [("earlier", pd.Timestamp.min.tz_localize("UTC"), days[0])]
    for i, d in enumerate(days):
        stop = days[i + 1] if i + 1 < len(days) else pd.Timestamp.max.tz_localize("UTC")
        out.append((d.strftime("%m-%d"), d, stop))
    return out


def moving_slices(start: str, end: str, width: int = 3) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """
    Windows of several days that move forward one day at a time, the last one taking everything after it.

    :param start: str, first day
    :param end: str, last day on which a window starts
    :param width: int, days per window
    :returns: list of (str, Timestamp, Timestamp), name, start and end of each window
    """
    days = pd.date_range(start, end, freq="D", tz="UTC")
    out = []
    for i, d in enumerate(days):
        stop = d + pd.Timedelta(days=width) if i + 1 < len(days) else pd.Timestamp.max.tz_localize("UTC")
        out.append((d.strftime("%m-%d"), d, stop))
    return out


def slice_edges(items: dict[str, pd.DataFrame], weights: dict[str, pd.Series], lo: float, hi: float,
                window: float = 300) -> pd.DataFrame:
    """
    Weighted account links from the items posted between two times, with rarity weights fixed in advance.

    :param items: dict of str to DataFrame, item tables with event_id, did, item, ts in seconds
    :param weights: dict of str to Series, rarity weight per item for the kinds that use one
    :param lo: float, slice start in seconds
    :param hi: float, slice end in seconds
    :param window: float, largest gap in seconds between two posts of a co-action
    :returns: DataFrame, a, b, coactions, weight
    """
    parts = []
    for kind, table in items.items():
        pairs, _ = sync_pairs(table[(table["ts"] >= lo) & (table["ts"] < hi)], window)
        if pairs.empty:
            continue
        pairs["w"] = pairs["item"].map(weights[kind]) if ITEM_KINDS[kind] else 1.0
        parts.append(pairs[["a", "b", "w"]])
    if not parts:
        return pd.DataFrame(columns=["a", "b", "coactions", "weight"])
    allp = pd.concat(parts)
    return allp.groupby(["a", "b"]).agg(coactions=("w", "size"), weight=("w", "sum")).reset_index()


def slice_graphs(items: dict[str, pd.DataFrame], slices: list, window: float = 300, min_size: int = 3,
                 seeds=range(10)) -> tuple[dict, dict]:
    """
    Links and Louvain communities of every slice.

    :param items: dict of str to DataFrame, item tables
    :param slices: list of (str, Timestamp, Timestamp), slices
    :param window: float, co-action window in seconds
    :param min_size: int, smallest community kept
    :param seeds: iterable of int, Louvain starts
    :returns: (dict, dict), links per slice and communities per slice as a dict of community id to account set
    """
    n_accounts = pd.concat([t["did"] for t in items.values()]).nunique()
    weights = {k: idf_weights(t, n_accounts) for k, t in items.items() if ITEM_KINDS[k]}
    edges, comms = {}, {}
    for name, lo, hi in slices:
        lo_s = max(lo.value, np.iinfo(np.int64).min + 1) / 1e9
        hi_s = hi.value / 1e9
        e = slice_edges(items, weights, lo_s, hi_s, window)
        edges[name] = e
        comms[name] = {}
        if len(e):
            c, _ = louvain_on_edges(e, "weight", seeds)
            c = c[c["community_size"] >= min_size]
            comms[name] = {f"{name}/{k}": frozenset(g["did"]) for k, g in c.groupby("community")}
    return edges, comms


def jaccard(a: frozenset, b: frozenset) -> float:
    """
    Accounts in both sets over accounts in either.

    :param a: frozenset, accounts
    :param b: frozenset, accounts
    :returns: float, similarity from 0 to 1
    """
    return len(a & b) / len(a | b) if a or b else 0.0


@dataclass
class Dynamic:
    """
    One dynamic community, the chain of slice communities that make it up.

    :param id: int, its number
    :param born: str, slice in which it started
    :param members: dict, slice name to account set
    :param fronts: list, slice names in order
    :param missed: int, slices in a row without a match
    :param dead: bool, whether it has ended
    :param merges: int, other dynamic communities that joined it
    :param splits: int, times it split into several slice communities
    :param parent: int or None, dynamic community it split from
    """

    id: int
    born: str
    members: dict = field(default_factory=dict)
    fronts: list = field(default_factory=list)
    missed: int = 0
    dead: bool = False
    merges: int = 0
    splits: int = 0
    parent: int | None = None

    @property
    def front(self) -> frozenset:
        return self.members[self.fronts[-1]]

    def lifetime(self, order: dict) -> int:
        """
        Slices from its first to its last community, counted inclusive.

        :param order: dict, slice name to position
        :returns: int, lifetime in slices
        """
        return order[self.fronts[-1]] - order[self.fronts[0]] + 1

    def stability(self) -> float:
        """
        Average Jaccard similarity of consecutive slice communities, 1 when the members never change.

        :returns: float, stability, missing for a community seen in one slice
        """
        sims = [jaccard(self.members[a], self.members[b]) for a, b in zip(self.fronts, self.fronts[1:])]
        return float(np.mean(sims)) if sims else np.nan


def track(comms: dict, order: list, theta: float = 0.3, patience: int = 2) -> tuple[list[Dynamic], pd.DataFrame]:
    """
    Follow slice communities through time and record their life-cycle events.

    :param comms: dict, slice name to dict of community id to account set
    :param order: list of str, slice names in time order
    :param theta: float, smallest Jaccard similarity that counts as a match
    :param patience: int, slices in a row without a match after which a dynamic community has died
    :returns: (list of Dynamic, DataFrame), the dynamic communities and one row per event with slice, event,
        dynamic and size
    """
    dyn: list[Dynamic] = []
    events = []
    for name in order:
        alive = [d for d in dyn if not d.dead]
        current = comms.get(name, {})
        matches = {cid: [d for d in alive if jaccard(c, d.front) >= theta] for cid, c in current.items()}
        claimed: dict[int, list[str]] = {}
        for cid, ds in matches.items():
            for d in ds:
                claimed.setdefault(d.id, []).append(cid)
        taken = set()
        for cid, c in sorted(current.items(), key=lambda kv: -len(kv[1])):
            ds = matches[cid]
            if not ds:
                d = Dynamic(len(dyn), name, {name: c}, [name])
                dyn.append(d)
                events.append((name, "birth", d.id, len(c)))
                continue
            ds = sorted(ds, key=lambda d: -jaccard(c, d.front))
            keep = next((d for d in ds if d.id not in taken), None)
            if keep is None:
                parent = ds[0]
                keep = Dynamic(len(dyn), name, {}, [], parent=parent.id)
                dyn.append(keep)
                parent.splits += 1
                events.append((name, "split", parent.id, len(c)))
            before = len(keep.front) if keep.fronts else len(c)
            keep.members[name] = c
            keep.fronts.append(name)
            keep.missed = 0
            taken.add(keep.id)
            others = [d for d in ds if d.id != keep.id and len(claimed[d.id]) == 1]
            for d in others:
                d.dead = True
                keep.merges += 1
                events.append((name, "merge", keep.id, len(c)))
            if keep.parent is None or keep.born != name:
                change = (len(c) - before) / before
                kind = "growth" if change > 0.25 else "contraction" if change < -0.25 else "continuation"
                events.append((name, kind, keep.id, len(c)))
        for d in alive:
            if d.id not in taken and not d.dead:
                d.missed += 1
                if d.missed >= patience:
                    d.dead = True
                    events.append((name, "death", d.id, len(d.front)))
    return dyn, pd.DataFrame(events, columns=["slice", "event", "dynamic", "size"])


def dynamic_features(edges: dict, dyn: list[Dynamic], order: list) -> pd.DataFrame:
    """
    The dynamic feature group per account. Accounts with no slice link are left out and get 0 when joined.

    :param edges: dict, slice name to links
    :param dyn: list of Dynamic, tracked communities
    :param order: list of str, slice names in time order
    :returns: DataFrame indexed by did with d_ columns
    """
    rows = [e.assign(slice=s) for s, e in edges.items() if len(e) and s != "earlier"]
    if not rows:
        return pd.DataFrame()
    links = pd.concat(rows)
    pair_days = links.groupby(["a", "b"])["slice"].nunique().rename("days").reset_index()
    both = pd.concat([pair_days.rename(columns={"a": "did", "b": "partner"}),
                      pair_days.rename(columns={"b": "did", "a": "partner"})])
    acc_days = pd.concat([links[["a", "slice"]].rename(columns={"a": "did"}),
                          links[["b", "slice"]].rename(columns={"b": "did"})]).groupby("did")["slice"].nunique()
    out = pd.DataFrame({
        "d_days_with_link": acc_days,
        "d_recurring_partner_share": both.groupby("did")["days"].agg(lambda s: float((s >= 2).mean())),
        "d_longest_link_days": both.groupby("did")["days"].max(),
    })
    pos = {s: i for i, s in enumerate(order)}
    best = {}
    for d in dyn:
        life = d.lifetime(pos)
        for accounts in d.members.values():
            for a in accounts:
                if a not in best or life > best[a].lifetime(pos):
                    best[a] = d
    out["d_community_lifetime"] = pd.Series({a: d.lifetime(pos) for a, d in best.items()})
    out["d_community_stability"] = pd.Series({a: d.stability() for a, d in best.items()})
    out["d_merge_split_events"] = pd.Series({a: d.merges + d.splits for a, d in best.items()})
    return out.rename_axis("did").fillna(0)


def lifecycle_table(events: pd.DataFrame, order: list) -> pd.DataFrame:
    """
    Count of each life-cycle event per slice.

    :param events: DataFrame, events from track
    :param order: list of str, slice names in time order
    :returns: DataFrame, slices by event kinds
    """
    kinds = ["birth", "continuation", "growth", "contraction", "merge", "split", "death"]
    t = events.groupby(["slice", "event"]).size().unstack(fill_value=0)
    return t.reindex(index=order, columns=kinds, fill_value=0)


def logistic_with_interval(X: np.ndarray, y: np.ndarray, steps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """
    Unpenalised logistic regression fitted by Newton's method, with Wald standard errors.

    :param X: numpy array, inputs with a leading column of ones
    :param y: numpy array, 0 or 1 outcome
    :param steps: int, Newton steps
    :returns: (numpy array, numpy array), coefficients and their standard errors
    """
    beta = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ beta))
        info = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(info, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    info = X.T @ (X * (p * (1 - p))[:, None])
    return beta, np.sqrt(np.diag(np.linalg.inv(info)))


def removal_by_activity(life: pd.Series, records: pd.Series, removed: pd.Series) -> dict:
    """
    Removal by how long an account's dynamic community lasted, within bands of records per account, and a logistic
    regression of removal on lifetime with the logarithm of records as a control.

    :param life: Series, longest community lifetime in days per account, 0 when in none
    :param records: Series, records per account made before its first label
    :param removed: Series of bool, removed by Bluesky
    :returns: dict, counts per cell and the lifetime coefficient with a 95 percent interval
    """
    records = records.fillna(0)
    life_band = pd.cut(life, [-1, 0, 1, 2, np.inf], labels=["none", "one day", "two days", "three or more days"])
    record_band = pd.cut(records, [-1, 0, 1, 5, np.inf], labels=["0", "1", "2 to 5", "6 or more"])
    cells = {}
    for rb in record_band.cat.categories:
        for lb in life_band.cat.categories:
            m = (record_band == rb) & (life_band == lb)
            if m.any():
                cells.setdefault(rb, {})[lb] = {"accounts": int(m.sum()), "removed": int((m & removed).sum()),
                                                "removed_share": float(removed[m].mean())}
    X = np.column_stack([np.ones(len(life)), life.to_numpy(float), np.log1p(records.to_numpy(float))])
    beta, se = logistic_with_interval(X, removed.to_numpy(float))
    low, high = beta[1] - 1.96 * se[1], beta[1] + 1.96 * se[1]
    return {"by_records_and_lifetime": cells,
            "logistic": {"lifetime_per_day": float(beta[1]), "lifetime_interval": [float(low), float(high)],
                         "odds_ratio_per_day": float(np.exp(beta[1])),
                         "odds_ratio_interval": [float(np.exp(low)), float(np.exp(high))],
                         "log_records": float(beta[2]), "log_records_interval":
                             [float(beta[2] - 1.96 * se[2]), float(beta[2] + 1.96 * se[2])]},
            "lifetime_effect_survives_control": bool(low > 0)}
