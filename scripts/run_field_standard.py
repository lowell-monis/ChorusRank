"""
The field-standard track: groups found without any label, then checked.

The usual practice in coordination research is to find groups of accounts with an unsupervised method and then
check a sample of them by hand. This step collects the groups each unsupervised route found and describes them:
how many groups, how big, how many accounts, and how many of those accounts Bluesky removed.

    coornet_links            CooRnet on shared links
    coornet_texts_and_links  CooRnet on shared links and near-duplicate texts
    farres_triads            the Rodriguez Farres et al. (2025) rule, triads of three accounts sharing four items within 20 minutes,
                             which overlap, so their accounts are counted once
    timing_clusters          near-duplicate clusters that passed the timing test
    timing_communities       co-activity communities that passed the timing test

With --gold, and when settled gold batches exist, each route is also measured against the hand labels of the gold accounts it
flags, weighted to the population, and the timing clusters against the hand labels of the gold clusters. Only
batches named with --batches are read.

Output is data/processed/field_standard/<snapshot>/report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_gold  # noqa: E402

from chorusrank.gold import share_by, weighted_flag  # noqa: E402
from chorusrank.features import excluded_accounts  # noqa: E402
from chorusrank.paths import snapshot_name, stage_dir  # noqa: E402


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--alpha", type=float, default=0.05, help="largest corrected p-value counted as in sync")
    ap.add_argument("--gold", action="store_true", help="also measure each route against the settled gold labels")
    ap.add_argument("--batches", default=None, help="comma-separated gold batches to read, every batch when omitted")
    return ap.parse_args()


def groups(snap: str, alpha: float) -> dict:
    """
    Groups each unsupervised route found. An account can belong to several near-duplicate clusters.

    :param snap: str, snapshot date
    :param alpha: float, largest corrected p-value counted as in sync
    :returns: dict, route name to a DataFrame with one row per account and group
    """
    comp = pd.read_parquet(stage_dir("comparisons", snap) / "accounts.parquet").set_index("did")
    out = {name: comp[name].dropna().astype(int).rename("group").reset_index()
           for name in ["coornet_links", "coornet_texts_and_links"]}
    farres = comp.index[comp["farres_flag"].fillna(False).astype(bool)]
    out["farres_triads"] = pd.DataFrame({"did": farres, "group": 0})
    sig = stage_dir("significance", snap)
    nd = pd.read_parquet(sig / "nd_clusters.parquet")
    in_sync = set(nd.loc[nd["q"] <= alpha, "cluster_key"])
    posts = pd.read_parquet(stage_dir("similarity", snap) / "posts.parquet", columns=["did", "nd_cluster"])
    posts = posts[posts["nd_cluster"].isin(in_sync)].drop_duplicates(["did", "nd_cluster"])
    out["timing_clusters"] = posts.rename(columns={"nd_cluster": "group"})
    cc = pd.read_parquet(sig / "community_clusters.parquet")
    sync_comm = set(cc.loc[cc["q"] <= alpha, "cluster_key"])
    comm = pd.read_parquet(stage_dir("graph", snap) / "communities.parquet").set_index("did")["community"]
    out["timing_communities"] = comm[comm.isin(sync_comm)].rename("group").reset_index()
    return out


def describe(group: pd.DataFrame, removed: pd.Series, base_rate: float) -> dict:
    """
    Size and removal rate of one route's groups.

    :param group: DataFrame, did and group, one row per account and group
    :param removed: Series, 1 when the account was removed, every account
    :param base_rate: float, removal share over all accounts
    :returns: dict, counts, sizes and removal measures
    """
    sizes = group.groupby("group")["did"].nunique()
    accounts = pd.Index(group["did"].unique())
    hit = removed.reindex(accounts).fillna(0)
    by_group = removed.reindex(group["did"]).fillna(0).groupby(group["group"].to_numpy()).max()
    share = float(hit.mean()) if len(hit) else 0.0
    return {"groups": int(len(sizes)), "accounts": int(len(accounts)),
            "smallest_group": int(sizes.min()) if len(sizes) else 0,
            "median_group": float(sizes.median()) if len(sizes) else 0.0,
            "largest_group": int(sizes.max()) if len(sizes) else 0,
            "removed": int(hit.sum()), "removed_share": share,
            "times_base_rate": share / base_rate if base_rate else None,
            "groups_with_a_removed_account": int(by_group.sum())}


def main():
    """Describe every route's groups, and measure them on settled gold labels when there are any."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        run_gold.ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did")
    # accounts labelled before any of their posts are left out here as in every track
    excluded = excluded_accounts(snap)
    removed = labels["y_strict"].eq(1).astype(int).drop(excluded, errors="ignore")
    base_rate = float(removed.mean())
    found = {name: g[~g["did"].isin(excluded)] for name, g in groups(snap, args.alpha).items()}
    report = {"snapshot": snap, "alpha": args.alpha, "base_rate": base_rate,
              "routes": {name: describe(g, removed, base_rate) for name, g in found.items()}}

    triads = json.loads((stage_dir("comparisons", snap) / "report.json").read_text())["farres_texts_and_links"]["triads"]
    report["routes"]["farres_triads"].update(groups=triads, smallest_group=3, median_group=3.0, largest_group=3)

    out_gold = stage_dir("gold", snap)
    settled = run_gold.settled_batches(out_gold) if args.gold and out_gold.exists() else []
    if settled:
        key = run_gold.load_key(out_gold, settled)
        acc = key[key["kind"] == "account"].join(run_gold.settled_labels(out_gold, settled, "accounts").rename("final"),
                                                  how="inner")
        acc = run_gold.drop_excluded(acc[acc["final"] != "UNCERTAIN"], snap)
        gold = acc["final"] == "INAUTHENTIC_COORDINATED"
        report["gold_batches"] = settled
        report["gold_accounts"] = {name: weighted_flag(gold, acc["id"].isin(set(g["did"])), acc["inclusion_probability"])
                                   for name, g in found.items()}
        cl = key[key["kind"] == "cluster"].join(run_gold.settled_labels(out_gold, settled, "clusters").rename("final"),
                                                 how="inner")
        cl = cl[cl["final"] != "UNCERTAIN"]
        if len(cl):
            report["gold_clusters_by_timing_test"] = share_by(
                cl["final"] == "COORDINATED", cl["stratum"].str.extract(r"(not_in_sync|in_sync)$")[0],
                cl["inclusion_probability"])
    out = stage_dir("field_standard", snap)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
