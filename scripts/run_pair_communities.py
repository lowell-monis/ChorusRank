"""
Communities rebuilt with the pair model, the plan's supervised similarity step.

The co-activity graph links accounts that posted the same thing within 5 minutes, which also links people
who share the same news story at the same moment. The pair model trained on hand-labelled clusters
(run_gold.py pairs) gives each link a probability that the two accounts really act together. Louvain is run
three ways: on the original co-activity weights, on those weights multiplied by the pair probability, and on
only the links with a pair probability of at least 0.5.

Each version is compared with the hand-labelled clusters. Links inside a labelled cluster use the
leave-one-cluster-out score, so a cluster is never judged with a model trained on its own label. For each
labelled cluster with at least two accounts in the graph, cohesion is the share of those accounts that land in
one community, and kept is the share of its accounts still linked to anyone. Good communities keep
coordinated clusters together and drop or split the coincidental ones. Output is
data/processed/gold/<snapshot>/pair_communities.json.
"""

import argparse
import json

import pandas as pd

from chorusrank.graph import attach_pair_scores, louvain_on_edges
from chorusrank.paths import GRAPH_RUN, snapshot_name, stage_dir


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict", help="model run holding gold_pair_scores.parquet")
    ap.add_argument("--cut", type=float, default=0.5, help="pair probability a link needs in the filtered version")
    return ap.parse_args()


def cluster_fit(comm: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """
    How each labelled cluster's accounts fall into communities.

    :param comm: DataFrame, did and community
    :param members: DataFrame, cluster, coordinated, did
    :returns: DataFrame, per cluster the label, accounts, accounts still linked, and cohesion
    """
    m = members.merge(comm[["did", "community"]], on="did", how="left")
    rows = []
    for cluster, g in m.groupby("cluster"):
        linked = g["community"].dropna()
        rows.append({"cluster": cluster, "coordinated": int(g["coordinated"].iloc[0]), "accounts": len(g),
                     "kept": len(linked) / len(g),
                     "cohesion": linked.value_counts().iloc[0] / len(linked) if len(linked) >= 2 else None})
    return pd.DataFrame(rows)


def summarize(fit: pd.DataFrame, comm: pd.DataFrame, q: float) -> dict:
    """
    Graph size, modularity, and mean kept share and cohesion for coordinated and other clusters.

    :param fit: DataFrame, output of cluster_fit
    :param comm: DataFrame, did, community, community_size
    :param q: float, modularity
    :returns: dict, summary
    """
    by = fit.groupby("coordinated")[["kept", "cohesion"]].mean().rename(index={0: "not_coordinated",
                                                                               1: "coordinated"})
    return {"accounts": len(comm), "communities": int(comm["community"].nunique()),
            "communities_size_3_plus": int((comm.drop_duplicates("community")["community_size"] >= 3).sum()),
            "modularity": q, "by_label": by.to_dict(orient="index")}


def main():
    """Build the three community versions and compare them with the labelled clusters."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    gold = stage_dir("gold", snap)
    edges = attach_pair_scores(pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet"),
                               stage_dir("models", snap, args.label))
    held = pd.read_parquet(gold / "pair_held_out.parquet")
    scored = edges.merge(held[["a", "b", "held_out_score"]].drop_duplicates(["a", "b"]), on=["a", "b"], how="left")
    edges["pair"] = scored["held_out_score"].fillna(scored["gold_pair_score"]).to_numpy()
    edges["pair_weight"] = edges["weight"] * edges["pair"]

    members = pd.concat([held[["cluster", "coordinated", "a"]].rename(columns={"a": "did"}),
                         held[["cluster", "coordinated", "b"]].rename(columns={"b": "did"})]).drop_duplicates()
    versions = {"co_activity_weights": (edges, "weight"), "pair_weighted": (edges, "pair_weight"),
                "pair_filtered": (edges[edges["pair"] >= args.cut], "weight")}
    report = {"cut": args.cut}
    for name, (e, weight) in versions.items():
        comm, q = louvain_on_edges(e, weight)
        report[name] = summarize(cluster_fit(comm, members), comm, q)
        print(name, json.dumps(report[name], default=float))
    (gold / "pair_communities.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
