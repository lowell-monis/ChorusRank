"""
Gold set, a small hand-labelled sample of accounts and near-duplicate clusters that does not depend on
Bluesky's moderation. Items are drawn from strata, groups sampled separately so rare kinds such as removed
accounts still show up. Each item keeps its inclusion probability, the chance it was drawn from its stratum,
so labelled shares can be weighted back to the whole population. Annotators see only the evidence pack,
never model scores, cluster ids, or removal status.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

ACCOUNT_SIZES = {"co_activity": 35, "removed": 25, "unusual": 15, "active": 25, "light": 20}
CLUSTER_BANDS = [(2, 3), (4, 9), (10, None)]
ACCOUNT_LABELS = ["INAUTHENTIC_COORDINATED", "ORGANIC_BENIGN", "UNCERTAIN"]
CLUSTER_LABELS = ["COORDINATED", "NOT_COORDINATED", "UNCERTAIN"]


def account_pools(accounts: pd.DataFrame, graph_dids: set, unusual: pd.Series, unusual_share: float = 0.01) -> pd.Series:
    """
    Put every account in exactly one pool. An account goes to the first pool it fits, in this order.
    co_activity is inside the co-activity graph, removed is a strict positive, unusual is in the top share of
    anomaly scores among the rest, active has at least 3 collected records, light has 1 or 2.

    :param accounts: DataFrame, preprocess accounts with did, y_strict, n_events
    :param graph_dids: set, accounts with at least one co-activity edge
    :param unusual: Series, anomaly score per did, higher meaning more unusual
    :param unusual_share: float, share of remaining accounts counted as unusual
    :returns: Series, pool name per did
    """
    a = accounts.set_index("did")
    pool = pd.Series(pd.NA, index=a.index, dtype="object")
    pool[a.index.isin(graph_dids)] = "co_activity"
    pool[pool.isna() & a["y_strict"].eq(1)] = "removed"
    rest = unusual.reindex(a.index)[pool.isna()]
    pool[rest[rest >= rest.quantile(1 - unusual_share)].index] = "unusual"
    pool[pool.isna() & (a["n_events"] >= 3)] = "active"
    pool[pool.isna()] = "light"
    return pool


def cluster_strata(clusters: pd.DataFrame, q_cut: float = 0.05) -> pd.Series:
    """
    Stratum of each tested near-duplicate cluster, its size band crossed with whether its timing test passed.

    :param clusters: DataFrame, significance output with cluster_key, the near-duplicate cluster id, n_accounts, q
    :param q_cut: float, corrected p-value below which a cluster counts as in sync
    :returns: Series, stratum name per near-duplicate cluster id
    """
    band = pd.Series("", index=clusters["cluster_key"].to_numpy())
    for low, high in CLUSTER_BANDS:
        inside = (clusters["n_accounts"] >= low) & (clusters["n_accounts"] <= (high or np.inf))
        band[inside.to_numpy()] = f"{low}-{high}" if high else f"{low}+"
    sync = np.where(clusters["q"].to_numpy() < q_cut, "in_sync", "not_in_sync")
    return band + " accounts " + sync


def stratified_sample(strata: pd.Series, sizes: dict, seed: int = 881, exclude=()) -> pd.DataFrame:
    """
    Simple random sample inside each stratum. A stratum smaller than its target is taken whole.

    Items in exclude were drawn in an earlier batch and are skipped. The inclusion probability is then for
    all batches together, the earlier draws plus this one over the stratum size, which is what the earlier
    items' probability becomes once both batches are scored together.

    :param strata: Series, stratum name per item id
    :param sizes: dict, items to draw per stratum
    :param seed: int, random seed
    :param exclude: collection, ids drawn in earlier batches
    :returns: DataFrame, id, stratum, stratum_size, inclusion_probability
    """
    rng = np.random.default_rng(seed)
    exclude = set(exclude)
    parts = []
    for name, n in sizes.items():
        ids = strata.index[strata == name].to_numpy()
        earlier = np.isin(ids, list(exclude))
        free = ids[~earlier]
        take = rng.choice(free, size=min(n, len(free)), replace=False)
        parts.append(pd.DataFrame({"id": take, "stratum": name, "stratum_size": len(ids),
                                   "inclusion_probability": (len(take) + earlier.sum()) / len(ids)}))
    return pd.concat(parts, ignore_index=True)


def combined_probability(key: pd.DataFrame) -> pd.Series:
    """
    Inclusion probability of every item once several batches are scored together. In each stratum it is the
    number of items drawn in all the given batches divided by the stratum size. When batches recorded slightly
    different stratum sizes, because a few clusters moved between strata in a rerun, the largest recorded size
    is used, which gives the smaller and more cautious probability.

    :param key: DataFrame, rows of the keys of the batches being combined, with kind, stratum, stratum_size
    :returns: Series, combined inclusion probability per row, aligned with key
    """
    by = [key["kind"], key["stratum"]]
    drawn = key.groupby(by)["stratum"].transform("size")
    size = key.groupby(by)["stratum_size"].transform("max")
    return (drawn / size).clip(upper=1.0)


def item_names(sample: pd.DataFrame, prefix: str, seed: int = 881, start: int = 1) -> pd.DataFrame:
    """
    Shuffle the sample and name its items, so the order and names reveal nothing about the strata.

    :param sample: DataFrame, output of stratified_sample
    :param prefix: str, A for accounts or C for clusters
    :param seed: int, random seed
    :param start: int, number of the first item, so a later batch continues the earlier names
    :returns: DataFrame, the sample with an item column, in shuffled order
    """
    out = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    out.insert(0, "item", [f"{prefix}{i:03d}" for i in range(start, start + len(out))])
    return out


def post_link(uri) -> str:
    """
    Web address of a post on bsky.app.

    :param uri: str, AT protocol address such as at://did/app.bsky.feed.post/rkey
    :returns: str, bsky.app address, empty when unknown
    """
    if not isinstance(uri, str) or "/app.bsky.feed.post/" not in uri:
        return ""
    did, rkey = uri.removeprefix("at://").split("/app.bsky.feed.post/")
    return f"https://bsky.app/profile/{did}/post/{rkey}"


def post_rows(posts: pd.DataFrame) -> pd.DataFrame:
    """
    Readable post rows for an evidence pack. A repost shows a link to the post it repeated.

    :param posts: DataFrame, preprocess posts
    :returns: DataFrame, time, kind, text, links, post_link
    """
    kind = np.select([posts["is_repost"], posts["is_reply"], posts["is_quote"]], ["repost", "reply", "quote"], "post")
    uri = posts["post_uri"].where(~posts["is_repost"], posts["reposted_uri"])
    return pd.DataFrame({"time": posts["ts"].dt.strftime("%Y-%m-%d %H:%M:%S UTC"), "kind": kind,
                         "text": posts["display_text"].fillna(""),
                         "links": posts["urls"].map(lambda u: " ".join(u) if u is not None else ""),
                         "post_link": uri.map(post_link)}, index=posts.index)


def account_evidence(items: pd.DataFrame, accounts: pd.DataFrame, posts: pd.DataFrame,
                     n_posts: int = 10, seed: int = 881) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evidence pack for sampled accounts, the profile and up to n_posts collected records in time order.

    :param items: DataFrame, named sample with item and id, the id being a did
    :param accounts: DataFrame, preprocess accounts
    :param posts: DataFrame, preprocess posts
    :param n_posts: int, most records shown per account
    :param seed: int, random seed for choosing records when there are more
    :returns: tuple of DataFrame, one row per account for labelling, and the records shown
    """
    a = accounts.set_index("did").loc[items["id"]]
    sheet = pd.DataFrame({
        "item": items["item"].to_numpy(),
        "handle": a["handle"].to_numpy(),
        "profile_link": "https://bsky.app/profile/" + a.index.to_series().to_numpy(),
        "display_name": a["display_name"].to_numpy(),
        "bio": a["description"].to_numpy(),
        "account_created": a["account_created_ts"].dt.strftime("%Y-%m-%d").to_numpy(),
        "followers": a["followers_count"].to_numpy(),
        "follows": a["follows_count"].to_numpy(),
        "posts_on_profile": a["posts_count"].to_numpy(),
        "records_collected": a["n_events"].to_numpy(),
        "label": "", "opened_live_profile": "", "notes": ""})
    chosen = (posts[posts["did"].isin(items["id"])].sample(frac=1, random_state=seed)
              .groupby("did").head(n_posts))
    shown = post_rows(chosen)
    shown.insert(0, "item", chosen["did"].map(items.set_index("id")["item"]))
    return sheet, shown.sort_values(["item", "time"]).reset_index(drop=True)


def cluster_evidence(items: pd.DataFrame, sim_posts: pd.DataFrame, posts: pd.DataFrame,
                     clusters: pd.DataFrame, n_posts: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evidence pack for sampled near-duplicate clusters, the first post of each account up to n_posts accounts.

    :param items: DataFrame, named sample with item and id, the id being a cluster
    :param sim_posts: DataFrame, similarity output with event_id, nd_cluster
    :param posts: DataFrame, preprocess posts
    :param clusters: DataFrame, significance output with cluster_key, n_accounts, n_posts
    :param n_posts: int, most accounts shown per cluster
    :returns: tuple of DataFrame, one row per cluster for labelling, and the posts shown
    """
    item_of = items.set_index("id")["item"]
    members = sim_posts.loc[sim_posts["nd_cluster"].isin(items["id"]), ["event_id", "nd_cluster"]].merge(
        posts, on="event_id").sort_values("ts")
    first = members.drop_duplicates(["nd_cluster", "did"]).groupby("nd_cluster").head(n_posts)
    shown = post_rows(first)
    shown.insert(0, "item", first["nd_cluster"].map(item_of))
    shown.insert(1, "handle", first["handle"])
    shown.insert(2, "profile_link", "https://bsky.app/profile/" + first["did"])
    size = clusters.set_index("cluster_key").loc[items["id"]]
    span = members.groupby("nd_cluster")["ts"].agg(["min", "max"]).loc[items["id"]]
    sheet = pd.DataFrame({
        "item": items["item"].to_numpy(),
        "accounts": size["n_accounts"].to_numpy(),
        "posts": size["n_posts"].to_numpy(),
        "first_post": span["min"].dt.strftime("%Y-%m-%d %H:%M:%S UTC").to_numpy(),
        "last_post": span["max"].dt.strftime("%Y-%m-%d %H:%M:%S UTC").to_numpy(),
        "label": "", "notes": ""})
    return sheet, shown.sort_values(["item", "time"]).reset_index(drop=True)


def write_workbook(path, sheets: dict, choices: dict) -> None:
    """
    Write sheets to one Excel file, with a drop-down list on each label column.

    :param path: Path, output file
    :param sheets: dict, sheet name to DataFrame, or to a list of text lines
    :param choices: dict, sheet name to the allowed labels of its label column
    """
    wb = Workbook()
    wb.remove(wb.active)
    for name, data in sheets.items():
        ws = wb.create_sheet(name)
        if isinstance(data, list):
            for line in data:
                ws.append([line])
            ws.column_dimensions["A"].width = 120
            continue
        ws.append(list(data.columns))
        for row in data.astype(object).where(data.notna(), "").itertuples(index=False):
            ws.append(list(row))
        ws.freeze_panes = "B2"
        if name in choices:
            col = chr(ord("A") + list(data.columns).index("label"))
            dv = DataValidation(type="list", formula1='"' + ",".join(choices[name]) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{len(data) + 1}")
    wb.save(path)


def read_labels(path, sheet: str) -> pd.Series:
    """
    Labels an annotator entered in one sheet.

    :param path: Path, filled annotator workbook
    :param sheet: str, accounts or clusters
    :returns: Series, label per item, blank labels left out
    """
    df = pd.read_excel(path, sheet_name=sheet, dtype=str)
    return df.set_index("item")["label"].str.strip().dropna()


def kappa_interval(a: pd.Series, b: pd.Series, n_boot: int = 1000, seed: int = 881) -> dict:
    """
    Cohen's kappa between two annotators, the agreement beyond what chance would give, where 1 is full
    agreement and 0 is chance level. The interval comes from resampling items with replacement.

    :param a: Series, first annotator's label per item
    :param b: Series, second annotator's label per item
    :param n_boot: int, resamples
    :param seed: int, random seed
    :returns: dict, items, raw agreement, kappa, and a 95 percent interval. When both annotators used a single
        label for every item, kappa is undefined, so kappa and its interval are None.
    """
    both = pd.concat([a, b], axis=1, join="inner").to_numpy()
    if len(both) == 0 or len(set(both[:, 0]) | set(both[:, 1])) < 2:
        agreement = float((both[:, 0] == both[:, 1]).mean()) if len(both) else None
        return {"items": len(both), "agreement": agreement, "kappa": None, "kappa_interval": None}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = both[rng.integers(0, len(both), len(both))]
        if len(set(s[:, 0]) | set(s[:, 1])) > 1:
            boots.append(cohen_kappa_score(s[:, 0], s[:, 1]))
    return {"items": len(both), "agreement": float((both[:, 0] == both[:, 1]).mean()),
            "kappa": float(cohen_kappa_score(both[:, 0], both[:, 1])),
            "kappa_interval": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))] if boots else None}


def weighted_share(flag: pd.Series, probability: pd.Series) -> float:
    """
    Estimated population share of items with a flag, each labelled item counting 1 / inclusion probability,
    the number of population items it stands for.

    :param flag: Series, True when the item has the property
    :param probability: Series, inclusion probability of each item
    :returns: float, estimated share
    """
    w = 1 / probability
    return float((flag * w).sum() / w.sum())


def weighted_share_interval(flag: pd.Series, probability: pd.Series, strata: pd.Series, n_boot: int = 2000,
                            seed: int = 881) -> list:
    """
    95 percent interval of a weighted share. Items are redrawn with replacement inside each stratum, the way
    they were sampled, and the share is recomputed each time.

    :param flag: Series, True when the item has the property
    :param probability: Series, inclusion probability of each item
    :param strata: Series, stratum of each item
    :param n_boot: int, redraws
    :param seed: int, random seed
    :returns: list, lower and upper bound
    """
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata.to_numpy() == s) for s in strata.unique()]
    f, p = flag.to_numpy(float), probability.to_numpy(float)
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(weighted_share(pd.Series(f[idx]), pd.Series(p[idx])))
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def weighted_ranking(gold: pd.Series, score: pd.Series, probability: pd.Series) -> dict:
    """
    How well a score ranks hand-labelled coordinated accounts above benign ones, each account weighted by
    1 / inclusion probability so the result describes the whole population rather than the sample.

    :param gold: Series, True for a coordinated account, indexed by item
    :param score: Series, score per item, higher meaning more suspicious, missing scores left out
    :param probability: Series, inclusion probability per item
    :returns: dict, items, coordinated items, weighted average precision, its value for a random ranking
        (the weighted coordinated share), and weighted ROC AUC
    """
    d = pd.concat([gold.rename("g"), score.rename("s"), (1 / probability).rename("w")], axis=1, join="inner")
    d = d.dropna()
    out = {"items": int(len(d)), "coordinated": int(d["g"].sum())}
    if d["g"].nunique() < 2:
        return out
    g, s, w = d["g"].astype(int).to_numpy(), d["s"].to_numpy(float), d["w"].to_numpy(float)
    out |= {"average_precision": float(average_precision_score(g, s, sample_weight=w)),
            "random_average_precision": float((g * w).sum() / w.sum()),
            "roc_auc": float(roc_auc_score(g, s, sample_weight=w))}
    return out


def weighted_flag(gold: pd.Series, flag: pd.Series, probability: pd.Series) -> dict:
    """
    Precision and recall of a yes or no flag, such as a Bluesky removal or a rule, against hand labels,
    weighted by 1 / inclusion probability.

    :param gold: Series, True for a coordinated account, indexed by item
    :param flag: Series, True where the flag fires
    :param probability: Series, inclusion probability per item
    :returns: dict, flagged items, weighted precision and weighted recall
    """
    d = pd.concat([gold.rename("g"), flag.rename("f"), (1 / probability).rename("w")], axis=1, join="inner")
    d = d.dropna()
    g, f, w = d["g"].astype(bool), d["f"].astype(bool), d["w"]
    hit = (w * (g & f)).sum()
    return {"items": int(len(d)), "flagged": int(f.sum()),
            "precision": float(hit / (w * f).sum()) if f.any() else None,
            "recall": float(hit / (w * g).sum()) if g.any() else None}


def share_by(gold: pd.Series, group: pd.Series, probability: pd.Series) -> dict:
    """
    Weighted share of coordinated items within each group, such as clusters that passed or failed the
    timing test.

    :param gold: Series, True for a coordinated item, indexed by item
    :param group: Series, group name per item
    :param probability: Series, inclusion probability per item
    :returns: dict, per group the items, coordinated items, and the weighted coordinated share
    """
    d = pd.concat([gold.rename("g"), group.rename("k"), probability.rename("p")], axis=1, join="inner").dropna()
    return {str(k): {"items": int(len(x)), "coordinated": int(x["g"].sum()),
                     "weighted_share": weighted_share(x["g"].astype(bool), x["p"])}
            for k, x in d.groupby("k")}
