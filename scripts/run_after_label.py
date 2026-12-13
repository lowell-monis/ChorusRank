"""
Count the records made after each account's first label evidence that reach the similarity and graph features.

The content and timing features already drop them. This step measures how many the near-duplicate search and the
co-activity graph still use, so the report can state the size of that limitation from the run itself. Output is
data/processed/features/<snapshot>/after_label.json.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from chorusrank.features.after_label import after_label_counts
from chorusrank.paths import GRAPH_RUN, SIMILARITY_RUN, snapshot_name, stage_dir


def main():
    """Count and write the after-label records."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    snap = snapshot_name(ap.parse_args().snapshot)
    pp = stage_dir("pp", snap)
    first = pd.read_parquet(pp / "labels.parquet").set_index("did")["label_first_ts"]
    counts = after_label_counts(
        pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "ts"]),
        pd.read_parquet(stage_dir("similarity", snap, SIMILARITY_RUN) / "posts.parquet",
                        columns=["event_id", "did", "nd_cluster"]),
        pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "communities.parquet", columns=["did"]),
        pd.read_parquet(pp / "post_entities.parquet", columns=["did", "ts"]),
        pd.read_parquet(pp / "interactions.parquet", columns=["src_did", "ts"]),
        first)
    out = stage_dir("features", snap) / "after_label.json"
    out.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
