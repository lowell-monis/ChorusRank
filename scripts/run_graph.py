"""
Build the temporal co-activity graph from the preprocessed snapshot and the near-duplicate clusters, run Louvain, and write
edges, communities, and a report to data/processed/graph/<snapshot>/<setting>.
"""

import argparse
import json
from pathlib import Path

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from chorusrank import snapshot
from chorusrank.graph import (
    ITEM_KINDS, WeightedGraph, best_louvain, build_edges, disparity_filter, graph_summary, item_tables,
    min_coaction_filter,
)

ROOT = Path(__file__).resolve().parents[1]
FILTERS = {"all": lambda e: e, "min2": min_coaction_filter, "disparity": disparity_filter}


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--similarity", default="char5_t0.6", help="similarity run folder")
    ap.add_argument("--window", type=float, default=300, help="main window in seconds")
    ap.add_argument("--sensitivity", type=float, nargs="*", default=[60, 3600, 86400])
    ap.add_argument("--filter", choices=list(FILTERS), default="all")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--kinds", nargs="+", choices=list(ITEM_KINDS), default=list(ITEM_KINDS),
                    help="item kinds that create edges")
    return ap.parse_args()


def run_louvain(edges: pd.DataFrame, seeds: int) -> tuple[pd.DataFrame, dict]:
    """
    Louvain on an edge list, checked against python-louvain on the same graph.

    :param edges: DataFrame, edges with a, b, weight
    :param seeds: int, number of seeds tried
    :returns: (DataFrame, dict), did and community per node, and comparison stats
    """
    nodes = pd.Index(pd.unique(pd.concat([edges["a"], edges["b"]])))
    ia, ib = nodes.get_indexer(edges["a"]), nodes.get_indexer(edges["b"])
    g = WeightedGraph.from_edges(len(nodes), ia, ib, edges["weight"].to_numpy())
    labels, q = best_louvain(g, seeds=range(seeds))

    G = nx.Graph()
    G.add_weighted_edges_from(zip(ia, ib, edges["weight"]))
    ref = max((community_louvain.best_partition(G, random_state=s) for s in range(seeds)),
              key=lambda p: community_louvain.modularity(p, G))
    ref_labels = np.array([ref[i] for i in range(len(nodes))])

    comm = pd.DataFrame({"did": nodes, "community": labels})
    comm["community_size"] = comm.groupby("community")["did"].transform("size")
    sizes = comm.drop_duplicates("community")["community_size"]
    stats = {
        "modularity": q, "modularity_python_louvain": community_louvain.modularity(ref, G),
        "nmi_vs_python_louvain": normalized_mutual_info_score(ref_labels, labels),
        "communities": int(len(sizes)), "communities_size_3_plus": int((sizes >= 3).sum()),
        "communities_size_10_plus": int((sizes >= 10).sum()), "largest_community": int(sizes.max()),
    }
    return comm, stats


def main():
    """Build graphs for each window, run Louvain on the main one, and write outputs."""
    args = parse_args()
    snap = args.snapshot or snapshot.latest_snapshot().name
    pp = ROOT / "data" / "processed" / "pp" / snap
    posts = pd.read_parquet(pp / "posts.parquet", columns=["event_id", "did", "ts"])
    sim_posts = pd.read_parquet(ROOT / "data" / "processed" / "similarity" / snap / args.similarity / "posts.parquet")
    tables = item_tables(sim_posts, posts, pd.read_parquet(pp / "post_entities.parquet"), pd.read_parquet(pp / "interactions.parquet"))
    items = {k: v for k, v in tables.items() if k in args.kinds}
    n_accounts = posts["did"].nunique()

    report = {"snapshot": snap, "similarity": args.similarity, "filter": args.filter, "kinds": args.kinds, "windows": {}}
    for window in sorted({args.window, *args.sensitivity}):
        edges, skips = build_edges(items, window, n_accounts)
        edges = FILTERS[args.filter](edges)
        by_kind = {f"edges_with_{k}": int((edges[f"n_{k}"] > 0).sum()) for k in args.kinds}
        report["windows"][str(int(window))] = graph_summary(edges) | by_kind | skips
        if window == args.window:
            main_edges = edges

    communities, report["louvain"] = run_louvain(main_edges, args.seeds)

    out = ROOT / "data" / "processed" / "graph" / snap / f"w{int(args.window)}_{args.filter}_{'-'.join(args.kinds)}"
    out.mkdir(parents=True, exist_ok=True)
    main_edges.to_parquet(out / "edges.parquet", index=False)
    communities.to_parquet(out / "communities.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
