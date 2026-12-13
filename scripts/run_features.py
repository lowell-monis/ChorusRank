"""
Build the account feature table and write it to data/processed/features/<snapshot>/features.parquet.
"""

import argparse
import json

from chorusrank.features import GROUPS, build, group_columns
from chorusrank.paths import GRAPH_RUN, SIMILARITY_RUN, snapshot_name, stage_dir


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--similarity", default=SIMILARITY_RUN)
    ap.add_argument("--graph", default=GRAPH_RUN)
    return ap.parse_args()


def main():
    """Build and save the feature table, and print its size per group."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    table = build(snap, args.similarity, args.graph)
    out = stage_dir("features", snap)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "features.parquet")
    report = {"accounts": len(table), "groups": {name: len(group_columns(table.columns, g)) for g, name in GROUPS.items()},
              "campaign_groups": int(table["group"].nunique()),
              "positives": {y: int((table[y] == 1).sum()) for y in ["y_strict", "y_sustained", "y_coord", "y_broad"]},
              "no_activity_before_label": int(table["no_activity_before_label"].sum()),
              "positives_left_out_of_modelling": {y: int(((table[y] == 1) & table["no_activity_before_label"]).sum())
                                                  for y in ["y_strict", "y_sustained", "y_coord", "y_broad"]}}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
