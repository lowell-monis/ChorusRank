"""
Gold set for hand labelling, in five steps: sample, score, pairs, links and evaluate.

sample draws 30 near-duplicate clusters and 120 accounts from strata and writes one Excel evidence pack per
annotator, plus a key that annotators must not open. Clusters are 5 per size band and timing result. The
plan's full gold set is 60 clusters and 240 accounts, so sample --batch 2 draws a second set of the same
size, skipping every account and cluster already drawn, and writes annotator_1_batch2.xlsx,
annotator_2_batch2.xlsx and key_batch2.csv beside the first set, which it leaves untouched. Its items are
numbered after the first set's, and its inclusion probabilities are for both batches together.
Accounts come from five pools, co-activity graph, removed by Bluesky, unusual by isolation forest, active
with 3 or more records, and light with 1 or 2.

score reads every batch whose packs both annotators have filled, or only the batches named with --batches. For each such batch it reports Cohen's kappa
for clusters and accounts, and writes an adjudication file listing both labels (adjudication.xlsx for the first
batch, adjudication_batch<n>.xlsx for later ones) if it does not exist yet. It also reports kappa for all labelled
batches together. Once adjudication files are settled, score reports label counts per stratum and weighted
estimates for the whole population over every settled batch. Each item's inclusion probability is then recomputed
over those batches together, the items drawn in its stratum in all of them divided by the stratum size, and the
value stored in its own key file is kept as batch_inclusion_probability. Removal by Bluesky is read from the
current labels, so a label fix after sampling is picked up. The key files, packs and adjudication files are only
read, never changed, except that a missing adjudication file is created.

evaluate needs at least one settled adjudication file and uses every settled batch. It measures, against the
settled labels and weighted back to the population, whether clusters that passed the timing test are more often coordinated, and how well each
account score ranks coordinated accounts: the classifier alone, the ChorusRank propagation variants (with the
alpha run_propagation.py chose), the isolation forest, and the yes or no flags Bluesky removal, the
20-minute rule, shared near-duplicate cluster, and co-activity graph membership. Output is evaluation.json.

pairs also uses every settled batch. It trains the pair model on every pair of accounts inside the
settled clusters, 1 when the cluster is coordinated, and tests it with one whole cluster left out at a time.
It reports how well held-out pairs and clusters are ranked, compares the removal-trained pair model on the
same links, and refits on all clusters to score every co-activity link for the variant confirmed_links_pair_model_gold. Run
run_propagation.py and then evaluate afterwards.

links is the fixed pair model. The pairs step trains on pairs inside labelled clusters, most of which never acted
within the five-minute window, and then scores co-activity links, a different kind of pair. links trains and
tests on co-activity links only. A link is labelled 1 when both accounts were judged coordinated or both belong
to a cluster judged coordinated, and 0 when both belong to a cluster judged not coordinated or one account was
judged coordinated and the other not. Other links are not used for training. Whole connected components of the
graph are held out together, so no held-out link shares an account with a training link. Output is links.json
and gold_link_scores.parquet in the model run folder.

Output goes to data/processed/gold/<snapshot>/, and the link scores to the model run folder.
"""

import argparse
import json

import numpy as np

import pandas as pd

from chorusrank.features.matrix import group_columns
from chorusrank.gold import (ACCOUNT_LABELS, ACCOUNT_SIZES, CLUSTER_LABELS, account_evidence, account_pools,
                             cluster_evidence, cluster_strata, combined_probability, item_names, kappa_interval,
                             post_link, read_labels,
                             share_by, stratified_sample, weighted_flag, weighted_ranking, weighted_share,
                             weighted_share_interval, write_workbook)
from chorusrank.graph.pairs import held_out_link_scores, link_components, link_labels
from chorusrank.graph import (attach_pair_scores, cluster_pairs, leave_one_cluster_out, pair_features,
                              propagate_scores, usable_variants, with_edge_evidence)
from chorusrank.models import make_classifier, positive_score, summary
from chorusrank.models import Detector
from chorusrank.features import excluded_accounts
from chorusrank.paths import snapshot_name, stage_dir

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
    ap.add_argument("step", choices=["sample", "score", "pairs", "links", "evaluate"])
    ap.add_argument("--label", default="y_strict",
                    help="model run folder whose scores evaluate uses, such as y_strict or y_strict_known_only")
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--clusters-per-stratum", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="overwrite packs that already exist")
    ap.add_argument("--batch", type=int, default=1, help="1 for the first set, 2 or more for a later set")
    ap.add_argument("--batches", default=None,
                    help="comma-separated batches that score, pairs and evaluate may read, every batch when omitted")
    return ap.parse_args()


def batch_name(name: str, batch: int) -> str:
    """
    File stem of a pack or key for one batch, unchanged for the first batch.

    :param name: str, stem such as annotator_1 or key
    :param batch: int, batch number
    :returns: str, stem with the batch suffix
    """
    return name if batch == 1 else f"{name}_batch{batch}"


def earlier_draws(out, batch: int, posts: pd.DataFrame, sim_posts: pd.DataFrame) -> tuple[set, set, int, int]:
    """
    Accounts and clusters drawn in earlier batches. Clusters are found through the posts shown in each
    earlier pack, because cluster numbers can differ between runs.

    :param out: Path, gold folder
    :param batch: int, batch being drawn
    :param posts: DataFrame, preprocess posts
    :param sim_posts: DataFrame, similarity output with event_id, nd_cluster
    :returns: tuple, account DIDs, cluster ids, accounts drawn, clusters drawn
    """
    dids, links = set(), set()
    n_acc = n_cl = 0
    for b in range(1, batch):
        key = pd.read_csv(out / f"{batch_name('key', b)}.csv")
        acc = key[key["kind"] == "account"]
        dids |= set(acc["id"])
        n_acc += len(acc)
        n_cl += int((key["kind"] == "cluster").sum())
        shown = pd.read_excel(out / f"{batch_name(ANNOTATORS[0], b)}.xlsx", sheet_name="cluster_posts")
        links |= set(shown["post_link"].dropna())
    link = posts["post_uri"].map(post_link)
    events = posts.loc[link.isin(links), "event_id"]
    clusters = set(sim_posts.loc[sim_posts["event_id"].isin(events), "nd_cluster"].dropna())
    return dids, clusters, n_acc, n_cl


def sample(snap: str, per_stratum: int, force: bool, batch: int = 1) -> None:
    """
    Draw the gold set, or a later batch of it, and write the evidence packs and the key.

    :param snap: str, snapshot date
    :param per_stratum: int, clusters drawn per cluster stratum
    :param force: bool, overwrite existing packs of this batch
    :param batch: int, 1 for the first set, higher for a later set that skips earlier draws
    """
    out = stage_dir("gold", snap)
    key_path = out / f"{batch_name('key', batch)}.csv"
    if key_path.exists() and not force:
        raise SystemExit(f"{key_path} already exists, pass --force to draw it again")
    out.mkdir(parents=True, exist_ok=True)
    pp = stage_dir("clean", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet")
    posts = pd.read_parquet(pp / "posts.parquet")
    sim_posts = pd.read_parquet(stage_dir("similarity", snap) / "posts.parquet")
    clusters = pd.read_parquet(stage_dir("significance", snap) / "nd_clusters.parquet")
    edges = pd.read_parquet(stage_dir("graph", snap) / "edges.parquet")
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")

    X = features[group_columns(features.columns, "pct")]
    unusual = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
    pools = account_pools(accounts, set(edges["a"]) | set(edges["b"]), unusual)
    strata = cluster_strata(clusters)
    seed = 881 + batch - 1
    old_dids, old_clusters, n_acc, n_cl = (earlier_draws(out, batch, posts, sim_posts) if batch > 1
                                           else (set(), set(), 0, 0))
    acc = item_names(stratified_sample(pools, ACCOUNT_SIZES, seed, old_dids), "A", seed, n_acc + 1)
    cl = item_names(stratified_sample(strata, {s: per_stratum for s in sorted(strata.unique())}, seed,
                                      old_clusters), "C", seed, n_cl + 1)

    acc_sheet, acc_posts = account_evidence(acc, accounts, posts)
    cl_sheet, cl_posts = cluster_evidence(cl, sim_posts, posts, clusters)
    sheets = {"instructions": INSTRUCTIONS, "clusters": cl_sheet, "cluster_posts": cl_posts,
              "accounts": acc_sheet, "account_posts": acc_posts}
    for name in ANNOTATORS:
        write_workbook(out / f"{batch_name(name, batch)}.xlsx", sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})

    y = accounts.set_index("did")["y_strict"]
    q = clusters.set_index("cluster_key")["q"]
    key = pd.concat([acc.assign(kind="account", y_strict=acc["id"].map(y)),
                     cl.assign(kind="cluster", q=cl["id"].map(q))], ignore_index=True)
    key.to_csv(key_path, index=False)
    print(f"{len(cl)} clusters and {len(acc)} accounts written to {out}")
    print(key.groupby(["kind", "stratum"]).agg(drawn=("id", "size"), stratum_size=("stratum_size", "first")))


ONLY_BATCHES = None


def batch_numbers(out) -> list:
    """
    Batches drawn so far, 1 for key.csv and n for each key_batch<n>.csv. When --batches is given, only those
    batches are returned, so packs still being labelled are never opened.

    :param out: Path, gold folder
    :returns: list of int, batch numbers in order
    """
    found = [1] if (out / "key.csv").exists() else []
    found += sorted(int(p.stem.removeprefix("key_batch")) for p in out.glob("key_batch*.csv"))
    if ONLY_BATCHES is not None:
        found = [b for b in found if b in ONLY_BATCHES]
    return found


def settled_batches(out) -> list:
    """
    Batches whose adjudication file exists and has a final label on every row, so their labels can be used.

    :param out: Path, gold folder
    :returns: list of int, batch numbers in order
    """
    done = []
    for b in batch_numbers(out):
        path = out / f"{batch_name('adjudication', b)}.xlsx"
        if path.exists() and all(
                pd.read_excel(path, sheet_name=s)["label"].fillna("").astype(str).str.strip().ne("").all()
                for s in ("clusters", "accounts")):
            done.append(b)
        elif path.exists():
            print(f"batch {b} adjudication still has blank labels and is left out")
    unsettled = sorted(set(ONLY_BATCHES or []) - set(done))
    if unsettled:
        raise SystemExit(f"batches {unsettled} were asked for but are not settled, so the run stops rather than "
                         "leave them out quietly")
    return done


def drop_excluded(acc: pd.DataFrame, snap: str) -> pd.DataFrame:
    """
    Gold accounts without those labelled before any of their posts, which every track leaves out. The others keep
    their inclusion probabilities, so the weighted results describe the population without those accounts.

    :param acc: DataFrame, gold account rows, indexed by item or by account id
    :param snap: str, snapshot date
    :returns: DataFrame, the rows kept
    """
    ids = acc.index if acc.index.name == "id" else acc["id"]
    return acc[~pd.Index(ids).isin(excluded_accounts(snap))]


def load_key(out, batches: list) -> pd.DataFrame:
    """
    Keys of the given batches in one table. Each item's inclusion probability is recomputed over these batches
    together, and the value stored in its own key file is kept as batch_inclusion_probability.

    :param out: Path, gold folder
    :param batches: list of int, batch numbers to combine
    :returns: DataFrame, key rows indexed by item, with a batch column
    """
    key = pd.concat([pd.read_csv(out / f"{batch_name('key', b)}.csv").assign(batch=b) for b in batches],
                    ignore_index=True)
    key["batch_inclusion_probability"] = key["inclusion_probability"]
    key["inclusion_probability"] = combined_probability(key)
    return key.set_index("item")


def settled_labels(out, batches: list, sheet: str) -> pd.Series:
    """
    Final labels from the adjudication files of the given batches.

    :param out: Path, gold folder
    :param batches: list of int, settled batch numbers
    :param sheet: str, clusters or accounts
    :returns: Series, final label per item
    """
    return pd.concat([read_labels(out / f"{batch_name('adjudication', b)}.xlsx", sheet) for b in batches])


def score(snap: str) -> None:
    """
    Agreement between annotators for each batch and for all labelled batches together, an adjudication file for
    each labelled batch that does not have one yet, and weighted results over every settled batch.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did")["y_strict"]
    report, pooled = {"agreement_by_batch": {}}, {"clusters": [], "accounts": []}
    for b in batch_numbers(out):
        both = {}
        for sheet in ("clusters", "accounts"):
            a, c = (read_labels(out / f"{batch_name(name, b)}.xlsx", sheet) for name in ANNOTATORS)
            both[sheet] = pd.concat([a.rename("label_1"), c.rename("label_2")], axis=1, join="inner")
        if all(df.empty for df in both.values()):
            print(f"batch {b} has no labels from both annotators yet")
            continue
        report["agreement_by_batch"][str(b)] = {
            sheet: kappa_interval(df["label_1"], df["label_2"]) for sheet, df in both.items()}
        for sheet, df in both.items():
            pooled[sheet].append(df)
        adj_path = out / f"{batch_name('adjudication', b)}.xlsx"
        if not adj_path.exists():
            sheets = {}
            for sheet, df in both.items():
                df = df.reset_index().rename(columns={"index": "item"})
                df["agree"] = df["label_1"] == df["label_2"]
                df["label"] = df["label_1"].where(df["agree"], "")
                sheets[sheet] = df
            write_workbook(adj_path, sheets, {"clusters": CLUSTER_LABELS, "accounts": ACCOUNT_LABELS})
            print(f"adjudication file written to {adj_path}, settle the blank labels and run score again")
    for sheet, parts in pooled.items():
        if parts:
            df = pd.concat(parts)
            report[f"{sheet}_agreement"] = kappa_interval(df["label_1"], df["label_2"])

    settled = settled_batches(out)
    report["settled_batches"] = settled
    if settled:
        key = load_key(out, settled)
        key = key[~(key["kind"].eq("account") & key["id"].isin(excluded_accounts(snap)))]
        key["y_strict"] = key["id"].map(labels).where(key["kind"] == "account")
        for sheet, positive in (("clusters", "COORDINATED"), ("accounts", "INAUTHENTIC_COORDINATED")):
            final = key.join(settled_labels(out, settled, sheet).rename("final"), how="inner")
            if final.empty:
                continue
            report[f"{sheet}_labels_by_stratum"] = final.groupby("stratum")["final"].value_counts().unstack(
                fill_value=0).to_dict(orient="index")
            sure = final[final["final"] != "UNCERTAIN"]
            report[f"{sheet}_weighted_share_{positive}"] = weighted_share(
                sure["final"] == positive, sure["inclusion_probability"])
            report[f"{sheet}_weighted_share_{positive}_interval"] = weighted_share_interval(
                sure["final"] == positive, sure["inclusion_probability"], sure["stratum"])
            report[f"{sheet}_population"] = int(sure.groupby("stratum")["stratum_size"].max().sum())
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
    settled = settled_batches(out)
    if not settled:
        raise SystemExit("run score first and settle the blank labels in the adjudication file")
    key = load_key(out, settled)
    report = {"label_run": label, "settled_batches": settled}

    cl = key[key["kind"] == "cluster"].join(settled_labels(out, settled, "clusters").rename("final"), how="inner")
    cl = cl[cl["final"] != "UNCERTAIN"]
    if len(cl):
        coordinated = cl["final"] == "COORDINATED"
        report["clusters_by_timing_test"] = share_by(
            coordinated, cl["stratum"].str.extract(r"(not_in_sync|in_sync)$")[0], cl["inclusion_probability"])
        report["clusters_by_size"] = share_by(
            coordinated, cl["stratum"].str.extract(r"^(\S+) accounts")[0], cl["inclusion_probability"])

    acc = key[key["kind"] == "account"].join(settled_labels(out, settled, "accounts").rename("final"), how="inner")
    acc = drop_excluded(acc[acc["final"] != "UNCERTAIN"], snap)
    if len(acc):
        gold = acc["final"] == "INAUTHENTIC_COORDINATED"
        p = acc["inclusion_probability"]
        did = acc["id"]
        run = stage_dir("models", snap, label)
        path = run / "all_scores.parquet" if (run / "all_scores.parquet").exists() else run / "scores.parquet"
        prior = pd.read_parquet(path).set_index("did")["score"]
        edges = attach_pair_scores(pd.read_parquet(stage_dir("graph", snap) / "edges.parquet"), run)
        chosen = json.loads((run / "propagation.json").read_text()) if (run / "propagation.json").exists() else {}
        scores = {"classifier_alone": prior}
        for name, options in usable_variants(edges).items():
            if name in chosen:
                scores[name] = propagate_scores(prior, edges, chosen[name]["alpha"], **options)
        features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
        X = features[group_columns(features.columns, "pct")]
        scores["isolation_forest"] = pd.Series(Detector("isolation_forest").fit(X).score(X), index=features.index)
        report["account_scores"] = {name: weighted_ranking(gold, s.reindex(did).set_axis(acc.index), p)
                                    for name, s in scores.items()}
        labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did")["y_strict"]
        f = features.reindex(did).set_axis(acc.index)
        flags = {"removed_by_bluesky_y_strict": labels.reindex(did).eq(1).set_axis(acc.index),
                 "20_minute_rule": f["s_sync_rule"].fillna(0) > 0,
                 "in_shared_near_duplicate_cluster": f["s_shared_post_share"].fillna(0) > 0,
                 "in_co_activity_graph": f["g_in_graph"].fillna(0) > 0}
        report["account_flags"] = {name: weighted_flag(gold, flag, p) for name, flag in flags.items()}
        report["accounts_by_pool"] = share_by(gold, acc["stratum"], p)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def cluster_members(out, batches: list) -> dict:
    """
    Accounts of each labelled cluster, read from the posts in the evidence packs, so the clusters match what
    the annotators saw even if cluster numbers differ between runs.

    :param out: Path, gold folder
    :param batches: list of int, batches whose packs are read
    :returns: dict, cluster item to set of account DIDs
    """
    posts = pd.concat([pd.read_excel(out / f"{batch_name(ANNOTATORS[0], b)}.xlsx", sheet_name="cluster_posts")
                       for b in batches])
    posts["did"] = posts["post_link"].str.extract(r"profile/([^/]+)/")[0]
    return posts.dropna(subset=["did"]).groupby("item")["did"].agg(set).to_dict()


def pairs(snap: str, label: str) -> None:
    """
    Train and test the pair model on hand-labelled clusters, then score every co-activity link with it.

    :param snap: str, snapshot date
    :param label: str, model run whose folder receives the link scores
    """
    out = stage_dir("gold", snap)
    settled = settled_batches(out)
    if not settled:
        raise SystemExit("run score first and settle the blank labels in the adjudication file")
    final = settled_labels(out, settled, "clusters")
    final = final[final != "UNCERTAIN"]
    run = stage_dir("models", snap, label)
    edges = attach_pair_scores(pd.read_parquet(stage_dir("graph", snap) / "edges.parquet"), run)
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")

    P = with_edge_evidence(cluster_pairs(cluster_members(out, settled), (final == "COORDINATED").to_dict()), edges)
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


def links(snap: str, label: str) -> None:
    """
    Train and test the pair model on co-activity links that carry gold labels, holding out whole components.

    :param snap: str, snapshot date
    :param label: str, model run whose folder receives the link scores
    """
    out = stage_dir("gold", snap)
    settled = settled_batches(out)
    if not settled:
        raise SystemExit("run score first and settle the blank labels in the adjudication file")
    key = load_key(out, settled)
    acc = key[key["kind"] == "account"].join(settled_labels(out, settled, "accounts").rename("final"), how="inner")
    acc = drop_excluded(acc[acc["final"] != "UNCERTAIN"], snap)
    accounts = pd.Series((acc["final"] == "INAUTHENTIC_COORDINATED").astype(int).to_numpy(), index=acc["id"])
    final = settled_labels(out, settled, "clusters")
    final = final[final != "UNCERTAIN"]
    members = cluster_members(out, settled)
    clusters = {item: (members[item], value == "COORDINATED") for item, value in final.items() if item in members}
    edges = pd.read_parquet(stage_dir("graph", snap) / "edges.parquet")
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    y = link_labels(edges, accounts, clusters)
    components = link_components(edges)
    labelled = y.notna()
    report = {"links": int(len(edges)), "labelled_links": int(labelled.sum()),
              "coordinated_links": int((y == 1).sum()), "components_with_labelled_links":
              int(components[labelled].nunique())}
    X = pair_features(edges, features)
    if labelled.sum() >= 10 and y[labelled].nunique() == 2 and components[labelled].nunique() >= 2:
        yl = y[labelled].astype(int).to_numpy()
        held = held_out_link_scores(X[labelled], yl, components[labelled].to_numpy())
        ok = ~np.isnan(held)
        report["held_out_links"] = summary(yl[ok], held[ok], ks=(10, 20)) if ok.any() and len(np.unique(yl[ok])) == 2 else None
        report["link_weight_only"] = summary(yl, edges.loc[labelled, "weight"].to_numpy(float), ks=(10, 20))
        model = make_classifier("logistic", {"C": 0.01}).fit(X[labelled], yl)
        edges[["a", "b"]].assign(gold_link_score=positive_score(model, X)).to_parquet(
            stage_dir("models", snap, label) / "gold_link_scores.parquet", index=False)
    else:
        report["note"] = "too few labelled links or components to train and test the pair model"
    (out / "links.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def main():
    """Run the chosen step on the chosen snapshot."""
    global ONLY_BATCHES
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    if args.step == "sample":
        sample(snap, args.clusters_per_stratum, args.force, args.batch)
    elif args.step == "score":
        score(snap)
    elif args.step == "pairs":
        pairs(snap, args.label)
    elif args.step == "links":
        links(snap, args.label)
    else:
        evaluate(snap, args.label)


if __name__ == "__main__":
    main()
