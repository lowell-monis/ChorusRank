"""
Run three published coordination detectors on the snapshot and compare them with ChorusRank.

CooRnet (Giglietto et al. 2020) runs on shared links, as the package does, and on shared links and
near-duplicate texts together, as its general version CooRTweet allows. The Rodriguez Farres et al. (2025) rule
and mixture model run on reposts as in the paper, and on links and near-duplicate texts, since the search-based
collection holds few reposts. SybilHunter (Mao et al. 2022) is trained on the training accounts of the same
locked split as the classifiers and scored on the test accounts.

Each detector's flagged accounts are compared with Bluesky's removals and with the co-activity communities. The
results go to data/processed/comparisons/<snapshot>/report.json and accounts.parquet.

    uv run python scripts/run_comparisons.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from chorusrank.graph import item_tables
from chorusrank.graph.comparisons import (
    components, coord_interval, coord_network, coord_shares, coordination_posterior, pair_features,
    sybilhunter, synchronized_triads, user_features,
)
from chorusrank.models.evaluate import target
from chorusrank.models.metrics import bootstrap_interval, summary
from chorusrank.models.splits import holdout
from chorusrank.paths import snapshot_name, stage_dir


def parse_args():
    """
    Command line options.

    :returns: Namespace, snapshot and label
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--label", default="y_strict")
    return parser.parse_args()


def removal(dids, labels: pd.Series) -> dict:
    """
    How many of a set of accounts Bluesky removed, against the overall rate.

    :param dids: iterable, flagged accounts
    :param labels: Series, 0 or 1 per account
    :returns: dict, accounts, removed, removed share and times the overall rate
    """
    dids = pd.Index(pd.unique(pd.Series(list(dids), dtype=object)))
    # accounts outside the modelling universe, which labels does not hold, are not counted
    dids = dids[dids.isin(labels.index)]
    y = labels.reindex(dids).fillna(0)
    share = float(y.mean()) if len(y) else 0.0
    return {"accounts": int(len(dids)), "removed": int(y.sum()), "removed_share": share,
            "times_base_rate": share / float(labels.mean()) if len(y) else 0.0}


def best_match(groups: pd.Series, communities: pd.Series, theta: float = 0.3) -> dict:
    """
    Compare a detector's groups with the co-activity communities by Jaccard overlap of their accounts, the
    measure Greene et al. (2010) use to match communities, and count groups whose best match reaches theta.

    :param groups: Series, group per account from the detector
    :param communities: Series, community per account in the co-activity graph
    :param theta: float, overlap needed to call two groups the same
    :returns: dict, groups, groups matched, accounts also in the co-activity graph
    """
    members = communities.groupby(communities).groups
    matched = 0
    for _, dids in groups.groupby(groups).groups.items():
        dids = set(dids)
        hits = communities.reindex(list(dids)).dropna().unique()
        best = max((len(dids & set(members[c])) / len(dids | set(members[c])) for c in hits), default=0.0)
        matched += best >= theta
    return {"groups": int(groups.nunique()), "groups_matched_at_0.3": int(matched),
            "accounts_in_co_activity_graph": int(groups.index.isin(communities.index).sum())}


def run_coornet(shares: pd.DataFrame, labels: pd.Series, communities: pd.Series) -> tuple[dict, pd.Series]:
    """
    CooRnet with its default settings on one table of shares.

    :param shares: DataFrame, did, item, ts
    :param labels: Series, 0 or 1 per account
    :param communities: Series, community per account in the co-activity graph
    :returns: (dict, Series), summary, and component per flagged account
    """
    interval = coord_interval(shares)
    co = coord_shares(shares, interval)
    net = coord_network(co)
    comp = components(net) if len(net) else pd.Series(dtype=int)
    out = {"interval_seconds": interval, "coordinated_shares": int(len(co)), "edges": int(len(net)),
           "min_edge_weight": int(net["weight"].min()) if len(net) else None,
           "removal": removal(comp.index, labels), "match": best_match(comp, communities) if len(comp) else {}}
    return out, comp


def run_farres(items: pd.DataFrame, labels: pd.Series) -> tuple[dict, pd.DataFrame]:
    """
    The Rodriguez Farres et al. rule, then the posterior mean of the coordination weight for each triad, using
    every item the three accounts share as the paper adds earlier common reposts.

    :param items: DataFrame, did, item, ts
    :param labels: Series, 0 or 1 per account
    :returns: (dict, DataFrame), summary, and triads with their posterior mean
    """
    triads = synchronized_triads(items)
    if triads.empty:
        return {"triads": 0, "removal": removal([], labels)}, triads
    first = items.groupby("item")["ts"].min()
    when = items.groupby(["did", "item"])["ts"].min()
    grid = np.linspace(0, 1, 101)
    means = []
    for t in triads.itertuples():
        trio = [t.a, t.b, t.c]
        common = set.intersection(*(set(when.loc[d].index) for d in trio))
        delays = np.array([[when.loc[(d, i)] - first[i] for d in trio] for i in sorted(common)])
        means.append(float((grid * coordination_posterior(delays)).sum()))
    triads = triads.assign(pi_mean=means)
    flagged = pd.unique(triads[["a", "b", "c"]].to_numpy().ravel())
    likely = pd.unique(triads.loc[triads["pi_mean"] > 0.5, ["a", "b", "c"]].to_numpy().ravel())
    return {"triads": int(len(triads)), "triads_pi_above_half": int((triads["pi_mean"] > 0.5).sum()),
            "removal": removal(flagged, labels), "removal_pi_above_half": removal(likely, labels)}, triads


def main():
    """Run the three detectors and write the comparison."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    pp = stage_dir("clean", snap)
    posts = pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "ts", "collection", "reposted_uri", "quote_uri"])
    sim_posts = pd.read_parquet(stage_dir("similarity", snap) / "posts.parquet")
    tables = item_tables(sim_posts, posts.dropna(subset=["ts"]), pd.read_parquet(pp / "post_entities.parquet"),
                         pd.read_parquet(pp / "interactions.parquet"))
    graph = stage_dir("graph", snap)
    edges = pd.read_parquet(graph / "edges.parquet")
    communities = pd.read_parquet(graph / "communities.parquet").set_index("did")["community"]
    full = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    table = target(full, args.label)
    labels = table["y"]
    report = {"snapshot": snap, "label": args.label}
    accounts = pd.DataFrame(index=table.index)

    links = tables["link"][["did", "item", "ts"]]
    texts_and_links = pd.concat([tables["nd"].assign(item=lambda d: "nd:" + d["item"].astype(str)),
                                 links.assign(item=lambda d: "link:" + d["item"].astype(str))])[["did", "item", "ts"]]
    print("CooRnet")
    report["coornet_links"], comp = run_coornet(links, labels, communities)
    accounts["coornet_links"] = comp.reindex(accounts.index)
    report["coornet_texts_and_links"], comp = run_coornet(texts_and_links, labels, communities)
    accounts["coornet_texts_and_links"] = comp.reindex(accounts.index)
    print(json.dumps({k: report[k]["interval_seconds"] for k in ("coornet_links", "coornet_texts_and_links")}))

    print("Rodriguez Farres rule")
    reposts = posts.dropna(subset=["ts", "reposted_uri"]).rename(columns={"reposted_uri": "item"})
    reposts = reposts.assign(ts=reposts["ts"].astype("int64") / 1e9)[["did", "item", "ts"]]
    report["farres_reposts"], triads = run_farres(reposts, labels)
    report["farres_reposts"]["reposts_with_time"] = int(len(reposts))
    report["farres_texts_and_links"], triads = run_farres(texts_and_links, labels)
    for col, rows in (("farres_flag", triads), ("farres_pi", triads)):
        if rows.empty:
            accounts[col] = np.nan
            continue
        long = rows.melt(id_vars=["pi_mean"], value_vars=["a", "b", "c"], value_name="did")
        best = long.groupby("did")["pi_mean"].max()
        accounts[col] = best.reindex(accounts.index) if col == "farres_pi" else best.reindex(accounts.index).notna()

    print("SybilHunter")
    y, groups = labels.to_numpy(), table["group"].to_numpy()
    train, test = holdout(y, groups)
    forward = posts["collection"].eq("app.bsky.feed.repost") | posts["quote_uri"].notna()
    users = user_features(posts.assign(is_forward=forward), table[["p_followers", "p_follows"]])
    shared = texts_and_links[["did", "item"]].drop_duplicates()
    pairs = pair_features(edges, tables["target"][["did", "item"]].drop_duplicates(), shared)
    scores = sybilhunter(users, pairs, labels, table.index[train])
    accounts = accounts.join(scores)
    s = scores["sybil_score"].reindex(table.index).to_numpy()
    report["sybilhunter"] = {"test": summary(y[test], s[test]) | {
        "average_precision_interval": bootstrap_interval(y[test], s[test], groups[test])},
        "user_classifier_only_test": summary(y[test], 1 - scores["S1"].reindex(table.index).to_numpy()[test]),
        "graph_accounts_in_test": int(table.index[test].isin(communities.index).sum())}
    print(json.dumps(report["sybilhunter"]["test"], default=float)[:300])

    out = stage_dir("comparisons", snap)
    out.mkdir(parents=True, exist_ok=True)
    accounts.reset_index(names="did").to_parquet(out / "accounts.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
