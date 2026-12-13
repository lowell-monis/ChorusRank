"""
Prospective test. Scores are frozen at the snapshot, then checked against accounts Bluesky removed after it.

A follow-up export of the live database goes to data/followup/<date>/, outside data/snapshot/, so the
snapshot stays the default for every other step. Its status histories are summarized with the same code as
preprocessing. An account counts as newly removed when its first takedown or suspension comes after the
snapshot's reference time and it was not a y_strict positive at the snapshot. Accounts already positive at
the snapshot are left out, so every account scored here was a negative or unknown when the scores were made.

Each score from the snapshot run is measured: the classifier's out-of-fold score (classifier_alone), every propagation
variant, the isolation forest, and the 20-minute rule. Output is data/processed/models/<snapshot>/<label>/
prospective.json.
"""

import argparse
import json

import pandas as pd

from chorusrank.features.matrix import group_columns
from chorusrank.models import Detector, summary
from chorusrank.features import excluded_accounts
from chorusrank.paths import snapshot_name, stage_dir
from chorusrank.preprocess.labels import status_summary, status_timeline
from chorusrank.snapshot import ROOT, SNAPSHOT_DIR, export, load

FOLLOWUP_DIR = ROOT / "data" / "followup"


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--followup", default=None, help="follow-up export to use, a new one is made when omitted")
    ap.add_argument("--label", default="y_strict")
    return ap.parse_args()


def removed_after(status: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """
    Accounts whose first takedown or suspension is after the cutoff.

    :param status: DataFrame, status_history records
    :param cutoff: Timestamp, snapshot reference time
    :returns: Series, True or False per account indexed by did
    """
    s = status_summary(status_timeline(status))
    first = pd.concat([s.get("first_takendown_ts"), s.get("first_suspended_ts")], axis=1).min(axis=1)
    return first.gt(cutoff).fillna(False)


def main():
    """Export or reuse a follow-up, find accounts removed after the snapshot, and measure each frozen score."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    followup = args.followup or export(out_dir=FOLLOWUP_DIR).name
    manifest = json.loads((SNAPSHOT_DIR / snap / "manifest.json").read_text())
    cutoff = pd.Timestamp(manifest.get("reference_time") or manifest["exported_at"])
    followed = json.loads((FOLLOWUP_DIR / followup / "manifest.json").read_text())

    new = removed_after(load("status_history", followup, out_dir=FOLLOWUP_DIR), cutoff)
    run = stage_dir("models", snap, args.label)
    labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did")["y_strict"]
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    # accounts labelled before any of their posts are left out here as in every track
    pool = labels.index[labels.ne(1) & ~labels.index.isin(excluded_accounts(snap))]
    y = new.reindex(pool).fillna(False).astype(int)

    path = run / "all_scores.parquet" if (run / "all_scores.parquet").exists() else run / "scores.parquet"
    scores = {"classifier_alone": pd.read_parquet(path).set_index("did")["score"]}
    prop = run / "propagation_scores.parquet"
    if prop.exists():
        p = pd.read_parquet(prop).set_index("did")
        scores |= {c: p[c] for c in p.columns if c != "classifier_alone"}
    X = features[group_columns(features.columns, "pct")]
    scores["isolation_forest"] = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
    scores["20_minute_rule"] = features["s_sync_rule"].fillna(0)

    report = {"snapshot": snap, "snapshot_reference_time": str(cutoff), "followup": followup,
              "followup_exported_at": followed["exported_at"], "accounts": len(y),
              "newly_removed": int(y.sum()),
              "scores": {name: summary(y.to_numpy(), s.reindex(pool).fillna(s.min()).to_numpy())
                         for name, s in scores.items()}}
    (run / "prospective.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "scores"}, indent=2))
    for name, m in report["scores"].items():
        print(name, round(m["average_precision"], 4), "precision at 50", m["precision_at_50"],
              "lift", round(m["lift_at_50"], 1))


if __name__ == "__main__":
    main()
