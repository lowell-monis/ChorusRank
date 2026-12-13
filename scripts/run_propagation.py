"""
ChorusRank propagation on the co-activity graph, compared with the classifier's own scores.

The prior is each account's out-of-fold classifier score from scripts/run_models.py, so no account's prior
was trained on its own label. Campaign groups contain whole graph components and stay inside one fold, so
propagation never mixes scores across folds. alpha is chosen on the training accounts and the variants are
measured on the test accounts, on all accounts, and on the accounts inside the graph, where propagation can
change anything. The last two include the training accounts used to choose alpha, one setting only.
Results go to data/processed/models/<snapshot>/<label>/propagation.json.

Two accounts are linked when they posted the same or nearly the same text, shared the same web link, or replied
to the same account within five minutes of each other. A confirmed link is a link whose two accounts acted
together at least twice, or are both linked to a third account, so one-off coincidences are dropped.

classifier_alone is the classifier's score with no propagation. confirmed_links_unweighted spreads scores over
confirmed links with every link counting 1. all_links_weighted uses link weights over all links, and
confirmed_links_weighted uses link weights over confirmed links. confirmed_links_pair_model_removals weights
confirmed links by the pair model's probability that both accounts share a removal label. That pair model is
trained only on links between training accounts, with out-of-fold scores for those links, and is written to
pair_scores.parquet. confirmed_links_pair_model_gold uses the pair model trained on hand-labelled clusters
(run_gold.py pairs) when gold_pair_scores.parquet exists. Its labels are coordination judgments, not removals,
so it never sees the labels measured here.

Two baselines from the plan. graph_alone uses the graph without any classifier score. Training accounts Bluesky
removed start at 1, every other account at 0, and risk spreads with restart, so a test account scores only
through its links. It is measured on test accounts only, since training accounts would see their own label.
sybilhunter_walk is SybilHunter (Mao et al. 2022) as published. It starts from the classifier score and
replaces each risk with its neighbours' average for log n steps, with no restart.
"""

import argparse
import json

import pandas as pd

import numpy as np

from chorusrank.graph import (ALPHAS, BASELINES, VARIANTS, attach_pair_scores, averaging_for, pair_scores, propagate,
                              propagate_scores, usable_variants, walk)
from chorusrank.models import summary
from chorusrank.paths import GRAPH_RUN, snapshot_name, stage_dir



def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict")
    ap.add_argument("--graph", default=GRAPH_RUN)
    return ap.parse_args()


def main():
    """Choose alpha per variant on training accounts, then measure every variant on test accounts."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    run = stage_dir("models", snap, args.label)
    scores = pd.read_parquet(run / "scores.parquet").set_index("did")
    edges = pd.read_parquet(stage_dir("graph", snap, args.graph) / "edges.parquet")
    train, test = ~scores["in_test"], scores["in_test"]
    y = scores["y"]

    in_graph = scores.index.isin(pd.concat([edges["a"], edges["b"]]))
    views = {"test": test.to_numpy(), "all_accounts": slice(None), "graph_accounts": in_graph}

    def measures(r):
        return {view: summary(y.to_numpy()[rows], r.to_numpy()[rows]) for view, rows in views.items()}

    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    pairs, pair_report = pair_scores(edges, features, y, train, scores["group"])
    pairs.to_parquet(run / "pair_scores.parquet", index=False)
    edges = attach_pair_scores(edges, run)
    print("pair model", {k: v for k, v in pair_report.items() if "links" in k and not isinstance(v, dict)})

    report = {"pair_model": pair_report, "graph_accounts": int(in_graph.sum()),
              "graph_positives": int(y[in_graph].sum()),
              "test_positives_in_graph": int(y[test & in_graph].sum()), "classifier_alone": measures(scores["score"])}
    out = pd.DataFrame({"did": scores.index, "classifier_alone": scores["score"].to_numpy()})
    for name, options in usable_variants(edges).items():
        by_alpha = {a: propagate_scores(scores["score"], edges, a, **options) for a in ALPHAS}
        fit = {a: summary(y[train].to_numpy(), r[train].to_numpy())["average_precision"] for a, r in by_alpha.items()}
        alpha = max(fit, key=fit.get)
        r = by_alpha[alpha]
        report[name] = {"alpha": alpha, "train_average_precision_by_alpha": fit} | measures(r)
        out[name] = r.to_numpy()
    P = averaging_for(scores["score"], edges, "weight", True)
    seeds = (y.eq(1) & train).astype(float)
    v1 = pd.Series(propagate(P, seeds.to_numpy(), 0.85), index=scores.index)
    report["graph_alone"] = {"alpha": 0.85, "test": summary(y[test].to_numpy(), v1[test].to_numpy())}
    steps = int(np.ceil(np.log(int(in_graph.sum()))))
    v2 = pd.Series(walk(P, scores["score"].to_numpy(), steps), index=scores.index)
    report["sybilhunter_walk"] = {"steps": steps} | measures(v2)
    out["sybilhunter_walk"] = v2.to_numpy()
    for name in report:
        if name in BASELINES + list(VARIANTS) and isinstance(report[name], dict):
            print(name, {v: round(report[name][v]["average_precision"], 4) for v in views if v in report[name]})
    out.to_parquet(run / "propagation_scores.parquet", index=False)
    (run / "propagation.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"written to {run}")


if __name__ == "__main__":
    main()
