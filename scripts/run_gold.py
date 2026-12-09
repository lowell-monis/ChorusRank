"""
Gold set for hand labelling, in two steps.

sample draws 30 near-duplicate clusters and 120 accounts from strata and writes one Excel evidence pack per
annotator, plus a key that annotators must not open. Clusters are 5 per size band and timing result.
Accounts come from five pools, co-activity graph, removed by Bluesky, unusual by isolation forest, active
with 3 or more records, and light with 1 or 2.

score reads both filled packs, reports Cohen's kappa for clusters and accounts, and writes an adjudication
file listing both labels. Once its final column is filled, score also reports label counts per stratum and
weighted estimates for the whole population. Removal by Bluesky is read from the current labels, so a
label fix after sampling is picked up.

Output goes to data/processed/gold/<snapshot>/.
"""

import argparse
import json

import pandas as pd

from chorusrank.features.matrix import group_columns
from chorusrank.gold import (ACCOUNT_LABELS, ACCOUNT_SIZES, CLUSTER_LABELS, account_evidence, account_pools,
                             cluster_evidence, cluster_strata, item_names, kappa_interval, read_labels,
                             stratified_sample, weighted_share, write_workbook)
from chorusrank.models import Detector
from chorusrank.paths import GRAPH_RUN, SIMILARITY_RUN, snapshot_name, stage_dir

ANNOTATORS = ("annotator_1", "annotator_2")
INSTRUCTIONS = [
    "ChorusRank gold set. Read config/labeling_rubric.md before starting.",
    "Label on your own. Do not look at the other annotator's file until both are finished.",
    "Do the clusters sheet first, then the accounts sheet. Pick each label from the drop-down list.",
    "clusters sheet. Is this group of accounts acting together, sharing a template, timing, or target, "
    "rather than reusing text by coincidence such as news headlines, quotes, lyrics, or one bot's feed?",
    "cluster_posts sheet. The first post of each account in the cluster, with times and links.",
    "accounts sheet. Is this account part of coordinated inauthentic activity?",
    "account_posts sheet. Up to 10 collected records of the account, with times and links.",
    "Judge from the pack first. Open the live profile only when unsure, and write yes in opened_live_profile "
    "when you do, because the live page can show whether Bluesky removed the account.",
    "Write a short reason in notes for every UNCERTAIN label and for any hard call.",
    "Record the minutes you spent at the bottom of the notes column of the accounts sheet.",
]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "score"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--clusters-per-stratum", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="overwrite packs that already exist")
    return ap.parse_args()


def sample(snap: str, per_stratum: int, force: bool) -> None:
    """
    Draw the gold set and write the evidence packs and the key.

    :param snap: str, snapshot date
    :param per_stratum: int, clusters drawn per cluster stratum
    :param force: bool, overwrite existing packs
    """
    out = stage_dir("gold", snap)
    if (out / "key.csv").exists() and not force:
        raise SystemExit(f"{out} already has a gold set, pass --force to draw a new one")
    out.mkdir(parents=True, exist_ok=True)
    pp = stage_dir("pp", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet")
    posts = pd.read_parquet(pp / "posts.parquet")
    sim_posts = pd.read_parquet(stage_dir("similarity", snap, SIMILARITY_RUN) / "posts.parquet")
    clusters = pd.read_parquet(stage_dir("significance", snap, GRAPH_RUN) / "nd_clusters.parquet")
    edges = pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet")
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")

    X = features[group_columns(features.columns, "pct")]
    unusual = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
    pools = account_pools(accounts, set(edges["a"]) | set(edges["b"]), unusual)
    acc = item_names(stratified_sample(pools, ACCOUNT_SIZES), "A")
    strata = cluster_strata(clusters)
    cl = item_names(stratified_sample(strata, {s: per_stratum for s in sorted(strata.unique())}), "C")

    acc_sheet, acc_posts = account_evidence(acc, accounts, posts)
    cl_sheet, cl_posts = cluster_evidence(cl, sim_posts, posts, clusters)
    sheets = {"instructions": INSTRUCTIONS, "clusters": cl_sheet, "cluster_posts": cl_posts,
              "accounts": acc_sheet, "account_posts": acc_posts}
    for name in ANNOTATORS:
        write_workbook(out / f"{name}.xlsx", sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})

    y = accounts.set_index("did")["y_strict"]
    q = clusters.set_index("cluster_key")["q"]
    key = pd.concat([acc.assign(kind="account", y_strict=acc["id"].map(y)),
                     cl.assign(kind="cluster", q=cl["id"].map(q))], ignore_index=True)
    key.to_csv(out / "key.csv", index=False)
    print(f"{len(cl)} clusters and {len(acc)} accounts written to {out}")
    print(key.groupby(["kind", "stratum"]).agg(drawn=("id", "size"), stratum_size=("stratum_size", "first")))


def score(snap: str) -> None:
    """
    Agreement between annotators, the adjudication file, and weighted results once it is filled.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    key = pd.read_csv(out / "key.csv").set_index("item")
    labels = pd.read_parquet(stage_dir("pp", snap) / "labels.parquet").set_index("did")["y_strict"]
    key["y_strict"] = key["id"].map(labels).where(key["kind"] == "account")
    report, both = {}, {}
    for sheet in ("clusters", "accounts"):
        a, b = (read_labels(out / f"{name}.xlsx", sheet) for name in ANNOTATORS)
        report[f"{sheet}_agreement"] = kappa_interval(a, b)
        both[sheet] = pd.concat([a.rename("label_1"), b.rename("label_2")], axis=1, join="inner")

    adj_path = out / "adjudication.xlsx"
    if not adj_path.exists():
        sheets = {}
        for sheet, df in both.items():
            df = df.reset_index().rename(columns={"index": "item"})
            df["agree"] = df["label_1"] == df["label_2"]
            df["label"] = df["label_1"].where(df["agree"], "")
            sheets[sheet] = df
        write_workbook(adj_path, sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})
        print(f"adjudication file written to {adj_path}, settle the blank labels and run score again")
    else:
        for sheet, positive in (("clusters", "COORDINATED"), ("accounts", "INAUTHENTIC_COORDINATED")):
            final = key.join(read_labels(adj_path, sheet).rename("final"), how="inner")
            if final.empty:
                continue
            report[f"{sheet}_labels_by_stratum"] = final.groupby("stratum")["final"].value_counts().unstack(
                fill_value=0).to_dict(orient="index")
            sure = final[final["final"] != "UNCERTAIN"]
            report[f"{sheet}_weighted_share_{positive}"] = weighted_share(
                sure["final"] == positive, sure["inclusion_probability"])
            if sheet == "accounts":
                kept = sure[sure["y_strict"] != 1]
                report["accounts_not_removed_weighted_share_coordinated"] = weighted_share(
                    kept["final"] == positive, kept["inclusion_probability"])
                coord = sure[sure["final"] == positive]
                report["coordinated_accounts_removed_by_bluesky"] = {
                    "coordinated": len(coord), "removed": int(coord["y_strict"].eq(1).sum())}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    """Run the chosen step on the chosen snapshot."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.step == "sample":
        sample(snap, args.clusters_per_stratum, args.force)
    else:
        score(snap)


if __name__ == "__main__":
    main()
