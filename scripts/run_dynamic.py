"""
The co-activity graph cut into time slices, with its communities followed through time by the method of
Greene, Doyle and Cunningham (2010).

Steps:
    build      slice graphs, Louvain communities and tracked dynamic communities for the main setting (one slice per
               day from 22 to 29 October, matching threshold 0.3) and for the checks (thresholds 0.2 and 0.5, and
               three-day windows moving one day at a time), the life-cycle table of each, and the dynamic feature
               group from the main setting
    compare    the selected removal classifier trained with and without the dynamic group on the locked test
               split, and the removal rate of accounts by how long their dynamic community lasted
    gold       the share of gold accounts judged coordinated by how long their dynamic community lasted, weighted
               to the population. Only batches named with --batches are read.

Posts made at or after an account's first removal evidence are dropped first, as for the content and timing
features. Output is data/processed/dynamic/<snapshot>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_gold  # noqa: E402

from chorusrank.features import group_columns  # noqa: E402
from chorusrank.gold import weighted_flag  # noqa: E402
from chorusrank.graph.coactivity import item_tables  # noqa: E402
from chorusrank.graph.dynamic import (daily_slices, dynamic_features, lifecycle_table, moving_slices,  # noqa: E402
                                      slice_graphs, track)
from chorusrank.models import holdout, select_and_test, target  # noqa: E402
from chorusrank.paths import SIMILARITY_RUN, snapshot_name, stage_dir  # noqa: E402

FIRST_DAY, LAST_DAY = "2026-10-22", "2026-10-29"
MAIN_THETA, CHECK_THETAS = 0.3, (0.2, 0.5)


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "compare", "gold"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--batches", default=None, help="comma-separated gold batches to read, every batch when omitted")
    return ap.parse_args()


def items_before_removal(snap: str) -> dict[str, pd.DataFrame]:
    """
    Timed item tables of the co-activity graph, without posts made at or after an account's first removal evidence.

    :param snap: str, snapshot date
    :returns: dict of str to DataFrame, item tables
    """
    pp = stage_dir("pp", snap)
    posts = pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "ts"])
    first = pd.read_parquet(pp / "labels.parquet").set_index("did")["label_first_ts"]
    cutoff = posts["did"].map(first)
    posts = posts[cutoff.isna() | (posts["ts"] < cutoff)]
    sim_posts = pd.read_parquet(stage_dir("similarity", snap, SIMILARITY_RUN) / "posts.parquet")
    sim_posts = sim_posts[sim_posts["event_id"].isin(posts["event_id"])]
    return item_tables(sim_posts, posts, pd.read_parquet(pp / "post_entities.parquet"),
                       pd.read_parquet(pp / "interactions.parquet"))


def summary(dyn, events, order) -> dict:
    """
    Counts and lifetimes of the dynamic communities of one setting.

    :param dyn: list of Dynamic, tracked communities
    :param events: DataFrame, life-cycle events
    :param order: list of str, slice names
    :returns: dict, summary
    """
    pos = {s: i for i, s in enumerate(order)}
    life = pd.Series([d.lifetime(pos) for d in dyn])
    return {"dynamic_communities": len(dyn),
            "accounts": len(set().union(*[a for d in dyn for a in d.members.values()])) if dyn else 0,
            "lifetime_counts": life.value_counts().sort_index().to_dict(),
            "lasting_two_or_more_slices": int((life >= 2).sum()),
            "events": events["event"].value_counts().to_dict(),
            "life_cycle_table": lifecycle_table(events, order).to_dict(orient="index")}


def build(snap: str) -> None:
    """
    Build the main setting and the checks, and write the life-cycle tables and the dynamic features.

    :param snap: str, snapshot date
    """
    items = items_before_removal(snap)
    out = stage_dir("dynamic", snap)
    out.mkdir(parents=True, exist_ok=True)
    report = {"first_day": FIRST_DAY, "last_day": LAST_DAY, "main_theta": MAIN_THETA}
    daily = daily_slices(FIRST_DAY, LAST_DAY)
    order = [s[0] for s in daily]
    edges, comms = slice_graphs(items, daily)
    report["slices"] = {s: {"links": int(len(edges[s])), "communities": len(comms[s])} for s in order}
    for theta in (MAIN_THETA, *CHECK_THETAS):
        dyn, events = track(comms, order, theta)
        report[f"daily_theta_{theta}"] = summary(dyn, events, order)
        print(f"daily theta {theta}: {len(dyn)} dynamic communities, "
              f"{report[f'daily_theta_{theta}']['lasting_two_or_more_slices']} last two or more slices")
        if theta == MAIN_THETA:
            main_dyn, main_events = dyn, events
    moving = moving_slices(FIRST_DAY, LAST_DAY)
    m_order = [s[0] for s in moving]
    m_edges, m_comms = slice_graphs(items, moving)
    m_dyn, m_events = track(m_comms, m_order, MAIN_THETA)
    report["moving_3_day_theta_0.3"] = summary(m_dyn, m_events, m_order)
    print(f"moving windows: {len(m_dyn)} dynamic communities")
    feats = dynamic_features(edges, main_dyn, order)
    feats.to_parquet(out / "features.parquet")
    pos = {s: i for i, s in enumerate(order)}
    members = pd.DataFrame([(d.id, s, a, d.lifetime(pos)) for d in main_dyn for s, acc in d.members.items() for a in acc],
                           columns=["dynamic", "slice", "did", "lifetime"])
    members.to_parquet(out / "members.parquet", index=False)
    main_events.to_parquet(out / "events.parquet", index=False)
    report["accounts_with_dynamic_features"] = int(len(feats))
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))


def lifetime_of_accounts(snap: str) -> pd.Series:
    """
    Longest lifetime, in daily slices, of any dynamic community each account belonged to.

    :param snap: str, snapshot date
    :returns: Series, lifetime per account
    """
    m = pd.read_parquet(stage_dir("dynamic", snap) / "members.parquet")
    return m.groupby("did")["lifetime"].max()


def compare(snap: str) -> None:
    """
    The selected removal classifier with and without the dynamic group on the locked test split, and the removal
    rate by community lifetime.

    :param snap: str, snapshot date
    """
    full = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    dyn = pd.read_parquet(stage_dir("dynamic", snap) / "features.parquet")
    full = full.join(dyn).fillna({c: 0 for c in dyn.columns})
    table = target(full, "y_strict")
    X, y, groups = table, table["y"].to_numpy(), table["group"].to_numpy()
    train, test = holdout(y, groups)
    best = json.loads((stage_dir("models", snap, "y_strict") / "report.json").read_text())["best_classifier"]
    result = {"classifier": best, "test_positives": int(y[test].sum())}
    for fs in ("pctsg", "pctsgd", "d"):
        f = select_and_test(best, X[group_columns(table.columns, fs)], y, groups, train, test)
        result[fs] = {"validation_average_precision": f.validation_ap, "test": f.test}
        print(f"  {fs} test {f.test['average_precision']:.3f}")
    life = lifetime_of_accounts(snap).reindex(full.index).fillna(0)
    removed = full["y_strict"].eq(1)
    bands = {"no dynamic community": life == 0, "one slice": life == 1, "two slices": life == 2,
             "three or more slices": life >= 3}
    result["removal_by_lifetime"] = {k: {"accounts": int(m.sum()), "removed": int((m & removed).sum()),
                                         "removed_share": float(removed[m].mean()) if m.any() else None}
                                     for k, m in bands.items()}
    result["base_rate"] = float(removed.mean())
    (stage_dir("dynamic", snap) / "compare.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result["removal_by_lifetime"], indent=2))


def gold(snap: str) -> None:
    """
    Share of gold accounts judged coordinated by how long their dynamic community lasted.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    settled = run_gold.settled_batches(out)
    if not settled:
        raise SystemExit("no settled gold batch")
    key = run_gold.load_key(out, settled)
    acc = key[key["kind"] == "account"].join(run_gold.settled_labels(out, settled, "accounts").rename("final"),
                                              how="inner")
    acc = acc[acc["final"] != "UNCERTAIN"]
    is_gold = acc["final"] == "INAUTHENTIC_COORDINATED"
    life = lifetime_of_accounts(snap).reindex(acc["id"]).fillna(0).set_axis(acc.index)
    p = acc["inclusion_probability"]
    report = {"settled_batches": settled, "gold_accounts": int(len(acc)), "gold_coordinated": int(is_gold.sum()),
              "in_any_dynamic_community": weighted_flag(is_gold, life >= 1, p),
              "community_lasting_two_or_more_slices": weighted_flag(is_gold, life >= 2, p),
              "by_lifetime": {k: {"accounts": int(m.sum()), "coordinated": int((m & is_gold).sum())}
                              for k, m in {"none": life == 0, "one slice": life == 1, "two or more": life >= 2}.items()}}
    (stage_dir("dynamic", snap) / "gold.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def main():
    """Run the chosen step."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        run_gold.ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    {"build": build, "compare": compare, "gold": gold}[args.step](snap)


if __name__ == "__main__":
    main()
