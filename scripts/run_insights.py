"""
Findings from the outputs of the earlier steps.

Overlap is how often Bluesky removed accounts that show each kind of coordination, against the base rate.
Records is how well the selected model ranks test accounts with 1, 2, 3 to 5, and 6 or more records. Leakage is
the same model scored with plain 5-fold splits and with splits that keep campaign groups together, and the gap
is how much a plain split overstates the result. Takedowns is how many strictly removed accounts are active
again. Label noise is the selected model's test result with reversed takedowns counted as removed, as in the
main run, and with them left out of the test set. A takedown Bluesky reversed may have been a mistake, so a
large change shows how much noisy labels hold the score down.

Results go to data/processed/models/<snapshot>/<label>/insights.json.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from chorusrank.features import excluded_accounts, group_columns
from chorusrank.models import grouped_folds, make_classifier, positive_score, target
from chorusrank.paths import snapshot_name, stage_dir

RECORD_BINS = [0, 1, 2, 5, np.inf]
RECORD_LABELS = ["1", "2", "3-5", "6+"]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict")
    return ap.parse_args()


def removal_rate(removed: pd.Series, member: np.ndarray) -> dict:
    """
    How often accounts in a group were removed, compared with all accounts.

    :param removed: Series, True for removed accounts
    :param member: numpy array, True for accounts in the group
    :returns: dict, group size, removed count, removed share, times the base rate, and share of all removed
    """
    share = float(removed[member].mean())
    return {"accounts": int(member.sum()), "removed": int(removed[member].sum()), "removed_share": share,
            "times_base_rate": share / float(removed.mean()),
            "share_of_all_removed": float(removed[member].sum() / removed.sum())}


def overlap(snap: str, removed: pd.Series) -> dict:
    """
    Removal rates for accounts that share a near-duplicate cluster with another account, sit in the
    co-activity graph, are in a cluster that passed the timing test, or are flagged by the 20-minute rule.

    :param snap: str, snapshot date
    :param removed: Series, True for removed accounts, indexed by did
    :returns: dict, base rate and removal_rate per group
    """
    sim = pd.read_parquet(stage_dir("similarity", snap) / "posts.parquet")
    edges = pd.read_parquet(stage_dir("graph", snap) / "edges.parquet")
    sig = pd.read_parquet(stage_dir("significance", snap) / "accounts.parquet").set_index("did")
    accounts = sim.groupby("nd_cluster")["did"].nunique()
    shared = sim.loc[sim["nd_cluster"].isin(accounts.index[accounts >= 2]), "did"]
    groups = {"shared_near_duplicate": shared, "co_activity_graph": pd.concat([edges["a"], edges["b"]]),
              "cluster_passed_timing_test": sig.index[sig["nd_min_q"] < 0.05],
              "rule_20_minutes": sig.index[sig["baseline_flag"].astype(bool)]}
    out = {"base_rate": float(removed.mean())}
    for name, dids in groups.items():
        out[name] = removal_rate(removed, removed.index.isin(dids))
    return out


def by_records(predictions: pd.DataFrame, records: pd.Series, column: str) -> dict:
    """
    Average precision of one model's test scores within buckets of collected records per account.

    :param predictions: DataFrame, test predictions with did, y, and a score column
    :param records: Series, records collected per did
    :param column: str, score column of the model
    :returns: dict, accounts, removed, average precision, and the random ranking's average precision per bucket
    """
    p = predictions.assign(bucket=pd.cut(predictions["did"].map(records), bins=RECORD_BINS, labels=RECORD_LABELS))
    out = {}
    for bucket, g in p.groupby("bucket", observed=True):
        out[str(bucket)] = {"accounts": len(g), "removed": int(g["y"].sum()), "random_average_precision": float(g["y"].mean()),
                            "average_precision": float(average_precision_score(g["y"], g[column])) if g["y"].any() else None}
    return out


def label_noise(predictions: pd.DataFrame, reinstated: pd.Series, column: str) -> dict:
    """
    Test average precision with and without the removed accounts that Bluesky later let back in.

    :param predictions: DataFrame, test predictions with did, y, and a score column
    :param reinstated: Series, True for removed accounts active again, indexed by did
    :param column: str, score column of the model
    :returns: dict, removed accounts and average precision for both versions of the test set
    """
    back = predictions["did"].map(reinstated).fillna(False).astype(bool) & predictions["y"].eq(1)
    kept = predictions[~back]
    return {"with_reinstated": {"removed": int(predictions["y"].sum()),
                                "average_precision": float(average_precision_score(predictions["y"], predictions[column]))},
            "without_reinstated": {"removed": int(kept["y"].sum()),
                                   "average_precision": float(average_precision_score(kept["y"], kept[column]))},
            "reinstated_in_test": int(back.sum())}


def leakage(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, name: str, params: dict) -> dict:
    """
    Average precision of one model under plain and grouped 5-fold splits.

    :param X: DataFrame, features
    :param y: numpy array, targets
    :param groups: numpy array, campaign group per account
    :param name: str, classifier name
    :param params: dict, classifier settings
    :returns: dict, per-fold and mean average precision for both kinds of split
    """
    def scores(folds):
        out = []
        for tr, te in folds:
            model = make_classifier(name, params).fit(X.iloc[tr], y[tr])
            out.append(float(average_precision_score(y[te], positive_score(model, X.iloc[te]))))
        return out

    plain = scores(StratifiedKFold(5, shuffle=True, random_state=881).split(X, y))
    grouped = scores(grouped_folds(y, groups, 5))
    return {"plain_folds": plain, "grouped_folds": grouped, "plain_mean": float(np.mean(plain)),
            "grouped_mean": float(np.mean(grouped))}


def main():
    """Compute every finding and write them to one file."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    run = stage_dir("models", snap, args.label)
    report = json.loads((run / "report.json").read_text())
    best = report["best_classifier"]
    accounts = pd.read_parquet(stage_dir("clean", snap) / "accounts.parquet").set_index("did")
    # accounts labelled before any of their posts are left out here as in every track
    accounts = accounts.drop(excluded_accounts(snap), errors="ignore")
    removed = accounts[args.label].eq(1)

    table = target(pd.read_parquet(stage_dir("features", snap) / "features.parquet"), args.label)
    features = group_columns(table.columns, "pctsg")
    predictions = pd.read_parquet(run / "test_predictions.parquet")
    out = {"snapshot": snap, "label": args.label, "model": f"{best}_pctsg",
           "overlap": overlap(snap, removed),
           "by_records": by_records(predictions, accounts["n_events"], f"{best}_pctsg"),
           "leakage": leakage(table[features], table["y"].to_numpy(), table["group"].to_numpy(), best,
                              report["classifiers"][f"{best}_pctsg"]["params"]),
           "label_noise": label_noise(predictions, removed & accounts["last_status"].eq("active"), f"{best}_pctsg"),
           "takedowns": {"strict_positives": int(removed.sum()),
                         "active_again": int((removed & accounts["last_status"].eq("active")).sum())}}
    (run / "insights.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
