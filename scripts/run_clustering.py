"""
Accounts clustered by their features alone, by k-means, DBSCAN and agglomerative clustering, with every setting
chosen without labels, then compared with each ground truth.

Steps:
    build   cluster every account on the five feature groups, choose k or eps without labels, and compare the
            clusters with the four removal labels
    gold    compare the clusters with the settled gold labels, weighted to the population. Only batches named with
            --batches are read.

Output is data/processed/clustering/<snapshot>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_gold  # noqa: E402

from chorusrank.features import excluded_accounts, group_columns  # noqa: E402
from chorusrank.models.clustering import (against_gold, against_label, choose_agglomerative, choose_dbscan,  # noqa: E402
                                          choose_kmeans, prepare)
from chorusrank.paths import snapshot_name, stage_dir  # noqa: E402

METHODS = ["kmeans", "dbscan", "agglomerative"]
LABELS = ["y_strict", "y_sustained", "y_coord", "y_broad"]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "gold"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--batches", default=None, help="comma-separated gold batches to read, every batch when omitted")
    return ap.parse_args()


def build(snap: str) -> None:
    """
    Cluster every account three ways and compare each clustering with the removal labels.

    :param snap: str, snapshot date
    """
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    Z = prepare(features[group_columns(features.columns, "pctsg")])
    kmeans, kmeans_table = choose_kmeans(Z)
    print(f"k-means chose k = {len(set(kmeans))}")
    dbscan, dbscan_settings = choose_dbscan(Z)
    print(f"DBSCAN eps {dbscan_settings['eps']:.2f}, {len(set(dbscan)) - (-1 in dbscan)} clusters, "
          f"{int((dbscan == -1).sum())} noise accounts")
    agglomerative, agglomerative_table = choose_agglomerative(Z)
    print(f"agglomerative chose {len(set(agglomerative))} clusters")
    clusters = pd.DataFrame({"kmeans": kmeans, "dbscan": dbscan, "agglomerative": agglomerative},
                            index=features.index)
    out = stage_dir("clustering", snap)
    out.mkdir(parents=True, exist_ok=True)
    clusters.rename_axis("did").to_parquet(out / "clusters.parquet")
    # accounts labelled before any of their posts count as unknown here as in every track
    known = features[LABELS].astype(float)
    known.loc[known.index.isin(excluded_accounts(snap))] = float("nan")
    report = {"accounts": int(len(features)), "features": int(Z.shape[1]),
              "kmeans_choice": kmeans_table.to_dict(orient="index"),
              "dbscan_choice": dbscan_settings | {"noise_accounts": int((dbscan == -1).sum())},
              "agglomerative_choice": agglomerative_table.to_dict(orient="index"),
              "against_removal": {m: {y: against_label(clusters[m].to_numpy(), known[y]) for y in LABELS}
                                  for m in METHODS}}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    for m in METHODS:
        r = report["against_removal"][m]["y_strict"]
        print(f"{m}: adjusted Rand {r['adjusted_rand_index']:.3f}, NMI {r['normalised_mutual_information']:.3f}")


def gold(snap: str) -> None:
    """
    Compare each clustering with the settled gold labels.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    settled = run_gold.settled_batches(out)
    if not settled:
        raise SystemExit("no settled gold batch")
    key = run_gold.load_key(out, settled)
    acc = key[key["kind"] == "account"].join(run_gold.settled_labels(out, settled, "accounts").rename("final"),
                                              how="inner")
    acc = run_gold.drop_excluded(acc[acc["final"] != "UNCERTAIN"].set_index("id"), snap)
    clusters = pd.read_parquet(stage_dir("clustering", snap) / "clusters.parquet").reindex(acc.index)
    known = clusters.notna().all(axis=1)
    acc, clusters = acc[known], clusters[known]
    is_gold = acc["final"] == "INAUTHENTIC_COORDINATED"
    report = {"settled_batches": settled, "gold_accounts": int(len(acc)), "gold_coordinated": int(is_gold.sum()),
              "methods": {m: against_gold(clusters[m].astype(int), is_gold, acc["inclusion_probability"])
                          for m in METHODS}}
    (stage_dir("clustering", snap) / "gold.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({m: {k: v for k, v in r.items() if k != "clusters"} for m, r in report["methods"].items()},
                     indent=2))


def main():
    """Run the chosen step."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        run_gold.ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    build(snap) if args.step == "build" else gold(snap)


if __name__ == "__main__":
    main()
