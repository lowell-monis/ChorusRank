"""
Gold set for hand labelling, in three steps.

sample draws 30 near-duplicate clusters and 120 accounts from strata and writes one Excel evidence pack per
annotator, plus a key that annotators must not open. Clusters are 5 per size band and timing result.
Accounts come from five pools, co-activity graph, removed by Bluesky, unusual by isolation forest, active
with 3 or more records, and light with 1 or 2.

score reads both filled packs, reports Cohen's kappa for clusters and accounts, and writes an adjudication
file listing both labels. Once its final column is filled, score also reports label counts per stratum and
weighted estimates for the whole population. Removal by Bluesky is read from the current labels, so a
label fix after sampling is picked up.

evaluate needs the filled adjudication file. It measures, against the settled labels and weighted back to
the population, whether clusters that passed the timing test are more often coordinated, and how well each
account score ranks coordinated accounts: the classifier (V0), ChorusRank propagation (V3 to V5, with the
alpha run_propagation.py chose), the isolation forest, and the yes or no flags Bluesky removal, the
20-minute rule, shared near-duplicate cluster, and co-activity graph membership. Output is evaluation.json.

pairs also needs the filled adjudication file. It trains the pair model on every pair of accounts inside the
settled clusters, 1 when the cluster is coordinated, and tests it with one whole cluster left out at a time.
It reports how well held-out pairs and clusters are ranked, compares the removal-trained pair model on the
same links, and refits on all clusters to score every co-activity link for propagation variant V7. Run
run_propagation.py and then evaluate afterwards.

Output goes to data/processed/gold/<snapshot>/, and the link scores to the model run folder.
"""

import argparse
import json

import pandas as pd

from chorusrank.features.matrix import group_columns
from chorusrank.gold import (ACCOUNT_LABELS, ACCOUNT_SIZES, CLUSTER_LABELS, account_evidence, account_pools,
                             cluster_evidence, cluster_strata, item_names, kappa_interval, read_labels,
                             share_by, stratified_sample, weighted_flag, weighted_ranking, weighted_share,
                             weighted_share_interval, write_workbook)
from chorusrank.graph import (attach_pair_scores, cluster_pairs, leave_one_cluster_out, pair_features,
                              propagate_scores, usable_variants, with_edge_evidence)
from chorusrank.models import make_classifier, positive_score, summary
from chorusrank.models import Detector
from chorusrank.paths import GRAPH_RUN, SIMILARITY_RUN, snapshot_name, stage_dir

ANNOTATORS = ("annotator_1", "annotator_2")
INSTRUCTIONS = [
    "ChorusRank gold set. Read config/labeling_rubric.md before starting.",
    "Label on your own. Do not look at the other annotator's file until both are finished.",
    "Do the clusters sheet first, then the accounts sheet. Pick each label from the drop-down list.",
    "clusters sheet. Is this group of accounts acting together, sharing a template, timing, or target, "
    "rather than reusing text by coincidence such as news headlines, quotes, lyrics, or one bot's feed?",
    "cluster_posts sheet. The first post of each account in the cluster, with times and links.",
    "accounts sheet. Is this account part of coordinated inauthentic activity?",
    "account_posts sheet. Up to 10 collected records of the account, with times and links.",
    "Judge from the pack first. Open the live profile only when unsure, and write yes in opened_live_profile "
    "when you do, because the live page can show whether Bluesky removed the account.",
    "Write a short reason in notes for every UNCERTAIN label and for any hard call.",
    "Record the minutes you spent at the bottom of the notes column of the accounts sheet.",
]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "score", "pairs", "evaluate"])
    ap.add_argument("--label", default="y_strict",
                    help="model run folder whose scores evaluate uses, such as y_strict or y_strict_known_only")
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--clusters-per-stratum", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="overwrite packs that already exist")
    return ap.parse_args()


def sample(snap: str, per_stratum: int, force: bool) -> None:
    """
    Draw the gold set and write the evidence packs and the key.

    :param snap: str, snapshot date
    :param per_stratum: int, clusters drawn per cluster stratum
    :param force: bool, overwrite existing packs
    """
    out = stage_dir("gold", snap)
    if (out / "key.csv").exists() and not force:
        raise SystemExit(f"{out} already has a gold set, pass --force to draw a new one")
    out.mkdir(parents=True, exist_ok=True)
    pp = stage_dir("pp", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet")
    posts = pd.read_parquet(pp / "posts.parquet")
    sim_posts = pd.read_parquet(stage_dir("similarity", snap, SIMILARITY_RUN) / "posts.parquet")
    clusters = pd.read_parquet(stage_dir("significance", snap, GRAPH_RUN) / "nd_clusters.parquet")
    edges = pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet")
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")

    X = features[group_columns(features.columns, "pct")]
    unusual = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
    pools = account_pools(accounts, set(edges["a"]) | set(edges["b"]), unusual)
    acc = item_names(stratified_sample(pools, ACCOUNT_SIZES), "A")
    strata = cluster_strata(clusters)
    cl = item_names(stratified_sample(strata, {s: per_stratum for s in sorted(strata.unique())}), "C")

    acc_sheet, acc_posts = account_evidence(acc, accounts, posts)
    cl_sheet, cl_posts = cluster_evidence(cl, sim_posts, posts, clusters)
    sheets = {"instructions": INSTRUCTIONS, "clusters": cl_sheet, "cluster_posts": cl_posts,
              "accounts": acc_sheet, "account_posts": acc_posts}
    for name in ANNOTATORS:
        write_workbook(out / f"{name}.xlsx", sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})

    y = accounts.set_index("did")["y_strict"]
    q = clusters.set_index("cluster_key")["q"]
    key = pd.concat([acc.assign(kind="account", y_strict=acc["id"].map(y)),
                     cl.assign(kind="cluster", q=cl["id"].map(q))], ignore_index=True)
    key.to_csv(out / "key.csv", index=False)
    print(f"{len(cl)} clusters and {len(acc)} accounts written to {out}")
    print(key.groupby(["kind", "stratum"]).agg(drawn=("id", "size"), stratum_size=("stratum_size", "first")))


def score(snap: str) -> None:
    """
    Agreement between annotators, the adjudication file, and weighted results once it is filled.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    key = pd.read_csv(out / "key.csv").set_index("item")
    labels = pd.read_parquet(stage_dir("pp", snap) / "labels.parquet").set_index("did")["y_strict"]
    key["y_strict"] = key["id"].map(labels).where(key["kind"] == "account")
    report, both = {}, {}
    for sheet in ("clusters", "accounts"):
        a, b = (read_labels(out / f"{name}.xlsx", sheet) for name in ANNOTATORS)
        report[f"{sheet}_agreement"] = kappa_interval(a, b)
        both[sheet] = pd.concat([a.rename("label_1"), b.rename("label_2")], axis=1, join="inner")

    adj_path = out / "adjudication.xlsx"
    if not adj_path.exists():
        sheets = {}
        for sheet, df in both.items():
            df = df.reset_index().rename(columns={"index": "item"})
            df["agree"] = df["label_1"] == df["label_2"]
            df["label"] = df["label_1"].where(df["agree"], "")
            sheets[sheet] = df
        write_workbook(adj_path, sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})
        print(f"adjudication file written to {adj_path}, settle the blank labels and run score again")
    else:
        for sheet, positive in (("clusters", "COORDINATED"), ("accounts", "INAUTHENTIC_COORDINATED")):
            final = key.join(read_labels(adj_path, sheet).rename("final"), how="inner")
            if final.empty:
                continue
            report[f"{sheet}_labels_by_stratum"] = final.groupby("stratum")["final"].value_counts().unstack(
                fill_value=0).to_dict(orient="index")
            sure = final[final["final"] != "UNCERTAIN"]
            report[f"{sheet}_weighted_share_{positive}"] = weighted_share(
                sure["final"] == positive, sure["inclusion_probability"])
            report[f"{sheet}_weighted_share_{positive}_interval"] = weighted_share_interval(
                sure["final"] == positive, sure["inclusion_probability"], sure["stratum"])
            report[f"{sheet}_population"] = int(sure.groupby("stratum")["stratum_size"].first().sum())
            if sheet == "accounts":
                kept = sure[sure["y_strict"] != 1]
                report["accounts_not_removed_weighted_share_coordinated"] = weighted_share(
                    kept["final"] == positive, kept["inclusion_probability"])
                report["accounts_not_removed_weighted_share_coordinated_interval"] = weighted_share_interval(
                    kept["final"] == positive, kept["inclusion_probability"], kept["stratum"])
                coord = sure[sure["final"] == positive]
                report["coordinated_accounts_removed_by_bluesky"] = {
                    "coordinated": len(coord), "removed": int(coord["y_strict"].eq(1).sum())}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def evaluate(snap: str, label: str) -> None:
    """
    Settled gold labels against the timing test, the account scores, and the yes or no flags.

    :param snap: str, snapshot date
    :param label: str, model run to take classifier scores and propagation settings from
    """
    out = stage_dir("gold", snap)
    adj = out / "adjudication.xlsx"
    if not adj.exists():
        raise SystemExit("run score first and settle the blank labels in adjudication.xlsx")
    key = pd.read_csv(out / "key.csv").set_index("item")
    report = {"label_run": label}

    cl = key[key["kind"] == "cluster"].join(read_labels(adj, "clusters").rename("final"), how="inner")
    cl = cl[cl["final"] != "UNCERTAIN"]
    if len(cl):
        coordinated = cl["final"] == "COORDINATED"
        report["clusters_by_timing_test"] = share_by(
            coordinated, cl["stratum"].str.extract(r"(not_in_sync|in_sync)$")[0], cl["inclusion_probability"])
        report["clusters_by_size"] = share_by(
            coordinated, cl["stratum"].str.extract(r"^(\S+) accounts")[0], cl["inclusion_probability"])

    acc = key[key["kind"] == "account"].join(read_labels(adj, "accounts").rename("final"), how="inner")
    acc = acc[acc["final"] != "UNCERTAIN"]
    if len(acc):
        gold = acc["final"] == "INAUTHENTIC_COORDINATED"
        p = acc["inclusion_probability"]
        did = acc["id"]
        run = stage_dir("models", snap, label)
        path = run / "all_scores.parquet" if (run / "all_scores.parquet").exists() else run / "scores.parquet"
        prior = pd.read_parquet(path).set_index("did")["score"]
        edges = attach_pair_scores(pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet"), run)
        chosen = json.loads((run / "propagation.json").read_text()) if (run / "propagation.json").exists() else {}
        scores = {"V0_classifier": prior}
        for name, options in usable_variants(edges).items():
            if name in chosen:
                scores[name] = propagate_scores(prior, edges, chosen[name]["alpha"], **options)
        features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
        X = features[group_columns(features.columns, "pct")]
        scores["isolation_forest"] = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
        report["account_scores"] = {name: weighted_ranking(gold, s.reindex(did).set_axis(acc.index), p)
                                    for name, s in scores.items()}
        labels = pd.read_parquet(stage_dir("pp", snap) / "labels.parquet").set_index("did")["y_strict"]
        f = features.reindex(did).set_axis(acc.index)
        flags = {"removed_by_bluesky_y_strict": labels.reindex(did).eq(1).set_axis(acc.index),
                 "20_minute_rule": f["s_sync_rule"].fillna(0) > 0,
                 "in_shared_near_duplicate_cluster": f["s_shared_post_share"].fillna(0) > 0,
                 "in_co_activity_graph": f["g_in_graph"].fillna(0) > 0}
        report["account_flags"] = {name: weighted_flag(gold, flag, p) for name, flag in flags.items()}
        report["accounts_by_pool"] = share_by(gold, acc["stratum"], p)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def cluster_members(out) -> dict:
    """
    Accounts of each labelled cluster, read from the posts in the evidence pack, so the clusters match what
    the annotators saw even if cluster numbers differ between runs.

    :param out: Path, gold folder
    :returns: dict, cluster item to set of account DIDs
    """
    posts = pd.read_excel(out / f"{ANNOTATORS[0]}.xlsx", sheet_name="cluster_posts")
    posts["did"] = posts["post_link"].str.extract(r"profile/([^/]+)/")[0]
    return posts.dropna(subset=["did"]).groupby("item")["did"].agg(set).to_dict()


def pairs(snap: str, label: str) -> None:
    """
    Train and test the pair model on hand-labelled clusters, then score every co-activity link with it.

    :param snap: str, snapshot date
    :param label: str, model run whose folder receives the link scores
    """
    out = stage_dir("gold", snap)
    final = read_labels(out / "adjudication.xlsx", "clusters")
    final = final[final != "UNCERTAIN"]
    run = stage_dir("models", snap, label)
    edges = attach_pair_scores(pd.read_parquet(stage_dir("graph", snap, GRAPH_RUN) / "edges.parquet"), run)
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")

    P = with_edge_evidence(cluster_pairs(cluster_members(out), (final == "COORDINATED").to_dict()), edges)
    X, y = pair_features(P, features), P["coordinated"].to_numpy()
    P["held_out_score"] = leave_one_cluster_out(X, y, P["cluster"].to_numpy())
    by_cluster = P.groupby("cluster").agg(coordinated=("coordinated", "first"), score=("held_out_score", "mean"))
    linked = P["n_nd"].add(P["n_link"]).add(P["n_target"]) > 0
    report = {"clusters": len(by_cluster), "coordinated_clusters": int(by_cluster["coordinated"].sum()),
              "pairs": len(P), "coordinated_pairs": int(y.sum()), "pairs_that_are_links": int(linked.sum()),
              "held_out_pairs": summary(y, P["held_out_score"].to_numpy()),
              "held_out_clusters": summary(by_cluster["coordinated"].to_numpy(), by_cluster["score"].to_numpy(),
                                           ks=(5, 10))}
    if "pair_score" in edges:
        on_links = P[linked].merge(edges[["a", "b", "pair_score"]], on=["a", "b"], how="left").dropna()
        report["removal_trained_pair_score_on_these_links"] = on_links.groupby("coordinated")[
            "pair_score"].mean().rename({0: "not_coordinated", 1: "coordinated"}).to_dict()

    model = make_classifier("logistic", {"C": 0.01}).fit(X, y)
    scored = pair_features(edges, features)
    edges[["a", "b"]].assign(gold_pair_score=positive_score(model, scored)).to_parquet(
        run / "gold_pair_scores.parquet", index=False)
    P[["a", "b", "cluster", "coordinated", "held_out_score"]].to_parquet(out / "pair_held_out.parquet", index=False)
    (out / "pairs.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def main():
    """Run the chosen step on the chosen snapshot."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.step == "sample":
        sample(snap, args.clusters_per_stratum, args.force)
    elif args.step == "score":
        score(snap)
    elif args.step == "pairs":
        pairs(snap, args.label)
    else:
        evaluate(snap, args.label)


if __name__ == "__main__":
    main()
