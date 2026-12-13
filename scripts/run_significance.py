"""
Cluster significance test on the preprocessed snapshot. Tests every near-duplicate cluster and every Louvain
community for tighter timing than chance, runs the twenty-minute synchrony baseline, and writes per-cluster
and per-account results to data/processed/significance/<snapshot>/, or to a folder named after the graph
setting inside it when it is not the main graph.

Near-duplicate clusters are formed from text alone, so their test is clean. Communities were built from
posts that were already close in time, so their p-values are descriptive only.
"""

import argparse
import json

import pandas as pd

from chorusrank.graph import item_tables
from chorusrank.graph.significance import (
    StratumShuffler, community_rows, nd_rows, permutation_test, post_strata, synchrony_baseline, select_testable,
)
from chorusrank.topics import family
from chorusrank.features import excluded_accounts
from chorusrank.paths import snapshot_name, stage_dir



def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--similarity", default=None, help="similarity run folder")
    ap.add_argument("--graph", default=None, help="graph run folder")
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=881)
    return ap.parse_args()


def describe(rows: pd.DataFrame, result: pd.DataFrame, posts: pd.DataFrame) -> pd.DataFrame:
    """
    Add size and dominant topic family to test results.

    :param rows: DataFrame, tested rows with cluster, cluster_key, did, pos
    :param result: DataFrame, permutation_test output
    :param posts: DataFrame, timed posts aligned with pos, with family
    :returns: DataFrame, result with cluster_key, n_accounts, n_posts, family
    """
    rows = rows.assign(family=posts["family"].to_numpy()[rows["pos"]])
    size = rows.groupby("cluster").agg(cluster_key=("cluster_key", "first"), n_accounts=("did", "nunique"),
                                       n_posts=("pos", "nunique"), family=("family", lambda f: f.mode().iloc[0]))
    return result.join(size, on="cluster")


def account_table(rows: pd.DataFrame, result: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Smallest p and q over the tested clusters each account belongs to.

    :param rows: DataFrame, tested rows with cluster and did
    :param result: DataFrame, permutation_test output
    :param prefix: str, column prefix such as nd or community
    :returns: DataFrame, min p and q per account indexed by did
    """
    m = rows[["cluster", "did"]].drop_duplicates().join(result.set_index("cluster")[["p", "q"]], on="cluster")
    return m.groupby("did")[["p", "q"]].min().add_prefix(f"{prefix}_min_")


def label_overlap(dids: pd.Index, labels: pd.Series) -> dict:
    """
    Known takedown positives among a set of accounts. Descriptive only, the labelled evaluation happens on the
    held-out split.

    :param dids: Index, accounts
    :param labels: Series, y_strict indexed by did
    :returns: dict, accounts, labelled positives, positive share
    """
    # accounts outside the modelling universe, which labels does not hold, are not counted
    dids = dids[dids.isin(labels.index)]
    pos = int(labels.reindex(dids).eq(1).sum())
    return {"accounts": len(dids), "y_strict_positive": pos, "positive_share": pos / len(dids) if len(dids) else None}


def main():
    """Run both tests and the baseline, then write the tables and report."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    pp = stage_dir("clean", snap)
    posts = pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "ts", "query_tag"]).dropna(subset=["ts"])
    posts = posts.reset_index(drop=True).assign(family=lambda d: family(d["query_tag"]))
    pos = pd.Series(posts.index, index=posts["event_id"])
    shuffler = StratumShuffler(*post_strata(posts), seed=args.seed)

    sim_posts = pd.read_parquet(stage_dir("similarity", snap, args.similarity) / "posts.parquet")
    graph_dir = stage_dir("graph", snap, args.graph)
    communities = pd.read_parquet(graph_dir / "communities.parquet")
    items = item_tables(sim_posts, posts, pd.read_parquet(pp / "post_entities.parquet"), pd.read_parquet(pp / "interactions.parquet"))
    labels = pd.read_parquet(pp / "labels.parquet", columns=["did", "y_strict"]).set_index("did")["y_strict"]
    labels = labels.drop(excluded_accounts(snap), errors="ignore")

    report = {"snapshot": snap, "similarity": args.similarity, "graph": args.graph, "perms": args.perms,
              "max_pairs": args.max_pairs, "alpha": args.alpha, "strata": int(shuffler.strata.max()) + 1}
    tables, accounts = {}, []
    for name, rows in {"nd": nd_rows(sim_posts, pos), "community": community_rows(items, communities, pos)}.items():
        rows = select_testable(rows)
        res = describe(rows, permutation_test(rows, shuffler, args.perms, args.max_pairs), posts)
        tables[name] = res
        accounts.append(account_table(rows, res, name))
        sig = res[res["q"] < args.alpha]
        sig_dids = pd.Index(rows.loc[rows["cluster"].isin(sig["cluster"]), "did"].unique())
        report[name] = {
            "tested": len(res), "significant": len(sig), "median_gap_s_tested": float(res["median_gap_s"].median()),
            "median_gap_s_significant": float(sig["median_gap_s"].median()) if len(sig) else None,
            "significant_by_family": sig["family"].value_counts().to_dict(),
            "accounts_tested": label_overlap(pd.Index(rows["did"].unique()), labels),
            "accounts_significant": label_overlap(sig_dids, labels),
        }

    baseline = synchrony_baseline(items, n_accounts=posts["did"].nunique())
    report["baseline_20min_4items_3accounts"] = label_overlap(pd.Index(baseline["did"]), labels)
    report["all_accounts"] = label_overlap(pd.Index(posts["did"].unique()), labels)

    acc = pd.concat(accounts, axis=1).join(baseline.set_index("did"), how="outer")
    acc["baseline_flag"] = acc.pop("triangles").notna()
    acc = acc.rename_axis("did").reset_index()

    out = stage_dir("significance", snap, args.graph)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}_clusters.parquet", index=False)
    acc.to_parquet(out / "accounts.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
