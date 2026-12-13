"""
Extend the human gold labels to every account, then train and test the final models on the extended labels.

Steps, run in this order:
    scores   every model's score for every account, the classifiers scored out of fold
    extend   calibrate every score on the settled gold accounts, combine them, write the extended labels and
             the list of uncertain accounts for human review
    final    the final models, measured two ways. Option A, the headline, holds out whole groups of accounts in
             five outer folds. In each fold the extension is refitted on the gold accounts of the other folds,
             the final models are trained on the extended labels of the other folds, and the held-out gold
             accounts are scored. Option B trains and tests on the extended labels after removing every feature
             that helped build them. Feature selection and class imbalance methods are compared in both.

Only batches named with --batches are read, so packs still being labelled are never opened. A batch is used
only when its adjudication file has a final label on every row.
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
from chorusrank.gold import weighted_flag, weighted_ranking  # noqa: E402
from chorusrank.models.detectors import Detector, make_classifier, positive_score  # noqa: E402
from chorusrank.models.evaluate import scores_for_all, select_and_test  # noqa: E402
from chorusrank.models.extension import Extension, label_free_folds, stacked_feature  # noqa: E402
from chorusrank.models.final import BALANCE, SELECTORS, final_pipeline, kept_features, removal_features  # noqa: E402
from chorusrank.models.metrics import best_f1_threshold, summary  # noqa: E402
from chorusrank.models.splits import grouped_folds, holdout  # noqa: E402
from chorusrank.paths import snapshot_name, stage_dir  # noqa: E402

CLASSIFIER_NAMES = ["logistic", "forest", "boosting", "ripper"]
PROPAGATION = ["sybilhunter_walk", "confirmed_links_unweighted", "all_links_weighted", "confirmed_links_weighted",
               "confirmed_links_pair_model_removals"]
COMPARISONS = ["coornet_links", "coornet_texts_and_links", "farres_pi", "sybil_score"]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["scores", "extend", "final"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict", help="removal label the earlier models were trained on")
    ap.add_argument("--batches", default=None, help="comma-separated gold batches to read, every batch when omitted")
    ap.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    return ap.parse_args()


def base_scores(snap: str, label: str) -> pd.DataFrame:
    """
    Every earlier model's score for every account. Classifiers trained on the removal label are scored out of
    fold, so no account is scored by a model trained on it. The pair-weighted propagation that used gold pairs
    is left out, because it was built from gold labels.

    :param snap: str, snapshot date
    :param label: str, removal label of the earlier models
    :returns: DataFrame, one column per model, indexed by account, missing scores set to the column minimum
    """
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    run = stage_dir("models", snap, label)
    report = json.loads((run / "report.json").read_text())
    y = features[label].eq(1).astype(int).to_numpy()
    groups = features["group"].astype(str).to_numpy()
    keep = ~features["no_activity_before_label"].fillna(False).astype(bool).to_numpy()
    out = {}
    for fs in ("p", "pctsg"):
        X = features[group_columns(features.columns, fs)]
        for name in CLASSIFIER_NAMES:
            params = report["classifiers"][f"{name}_{fs}"]["params"]
            out[f"{name}_{fs}"] = scores_for_all(name, params, X, y, groups, keep)
            print(f"{name}_{fs} scored")
    X = features[group_columns(features.columns, "pct")]
    for kind in Detector.KINDS:
        out[kind] = Detector(kind).fit(X).score(X)
    out["sync_rule_20min"] = features["s_sync_rule"].fillna(0).to_numpy()
    out["near_duplicate_member"] = features["s_shared_post_share"].fillna(0).to_numpy()
    scores = pd.DataFrame(out, index=features.index)
    prop = pd.read_parquet(run / "propagation_scores.parquet").set_index("did")
    scores = scores.join(prop[[c for c in PROPAGATION if c in prop.columns]])
    comp = pd.read_parquet(stage_dir("comparisons", snap) / "accounts.parquet").set_index("did")
    scores = scores.join(comp[[c for c in COMPARISONS if c in comp.columns]])
    return scores.apply(lambda s: s.fillna(s.min())).astype(float)


def gold_accounts(snap: str) -> tuple[pd.Series, pd.Series]:
    """
    Settled gold account labels and their weights, uncertain accounts left out.

    :param snap: str, snapshot date
    :returns: (Series, Series), 1 or 0 per account and inverse inclusion probability per account
    """
    out = stage_dir("gold", snap)
    settled = run_gold.settled_batches(out)
    if not settled:
        raise SystemExit("no settled gold batch, run run_gold.py score and settle the adjudication file")
    key = run_gold.load_key(out, settled)
    acc = key[key["kind"] == "account"].join(run_gold.settled_labels(out, settled, "accounts").rename("final"),
                                              how="inner")
    acc = run_gold.drop_excluded(acc[acc["final"] != "UNCERTAIN"].set_index("id"), snap)
    gold = (acc["final"] == "INAUTHENTIC_COORDINATED").astype(int)
    print(f"settled batches {settled}, {len(gold)} gold accounts, {int(gold.sum())} coordinated")
    return gold, acc["inclusion_probability"]


def load(snap: str, label: str):
    """
    Features, scores, gold labels, weights and groups restricted to accounts with features.

    :param snap: str, snapshot date
    :param label: str, removal label
    :returns: tuple, features, scores, gold, inclusion probability, groups
    """
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    scores = pd.read_parquet(stage_dir("extension", snap) / "base_scores.parquet").reindex(features.index)
    gold, probability = gold_accounts(snap)
    missing = gold.index.difference(features.index)
    if len(missing):
        print(f"{len(missing)} gold accounts have no features and are left out")
    gold, probability = gold.drop(missing), probability.drop(missing)
    return features, scores, gold, probability, features["group"].astype(str)


def extend(snap: str, label: str, method: str) -> None:
    """
    Fit the extension on every settled gold account and write the extended labels and the review list.

    :param snap: str, snapshot date
    :param label: str, removal label
    :param method: str, calibration method
    """
    features, scores, gold, probability, groups = load(snap, label)
    ext = Extension(method=method).fit(scores, gold, 1 / probability, groups)
    out = stage_dir("extension", snap)
    extended = ext.extended_labels(gold)
    pd.DataFrame({"probability": ext.probability, "extended": extended}).rename_axis("did").to_parquet(
        out / "extended_labels.parquet")
    ext.review_list(gold.index).rename_axis("did").to_parquet(out / "review_list.parquet")
    ext.calibrated_oof.assign(gold=gold, weight=1 / probability).rename_axis("did").to_parquet(
        out / "gold_calibrated.parquet")
    report = ext.report | {"settled_batches": run_gold.settled_batches(stage_dir("gold", snap)),
                           "extended_positive": int(extended.sum()), "accounts": int(len(extended)),
                           "removal_positive": int(features[label].eq(1).sum()),
                           "overlap_with_removal": int((extended.eq(1) & features[label].eq(1)).sum())}
    (out / f"extension_{method}.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "brier_by_model"}, indent=2, default=float))


def configurations() -> dict:
    """
    The final-model settings compared, feature selection with class weights and the imbalance methods with
    every feature.

    :returns: dict, name to (selector, balance)
    """
    out = {f"select_{s}": (s, "class_weight") for s in SELECTORS}
    out |= {f"balance_{b}": ("none", b) for b in BALANCE if b != "class_weight"}
    return out


def fit_config(selector: str, balance: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    """
    Fit one final pipeline, with its cut-off tuned on a grouped validation split when balance is cutoff.

    :param selector: str, feature selection method
    :param balance: str, imbalance method
    :param X: DataFrame, training features
    :param y: numpy array, extended labels of the training accounts
    :param groups: numpy array, groups of the training accounts
    :returns: (Pipeline, float), fitted pipeline and cut-off
    """
    threshold = 0.5
    if balance == "cutoff":
        fit_idx, val_idx = holdout(y, groups)
        inner = final_pipeline(selector, balance).fit(X.iloc[fit_idx], y[fit_idx])
        threshold = best_f1_threshold(y[val_idx], inner.predict_proba(X.iloc[val_idx])[:, 1])
    return final_pipeline(selector, balance).fit(X, y), threshold


def final(snap: str, label: str, method: str) -> None:
    """
    Option A and Option B for the four classifiers and for each feature selection and imbalance setting, each run
    twice. The headline leaves out Bluesky's removal, so a model can flag an account before Bluesky acts, and the
    comparison adds the removal features to every model, the stacked gold-target model included.

    :param snap: str, snapshot date
    :param label: str, removal label
    :param method: str, calibration method
    """
    features, scores, gold, probability, groups = load(snap, label)
    labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did").reindex(features.index)
    removal = removal_features(labels)
    static = features[group_columns(features.columns, "pctsg")]
    reduced = features[group_columns(features.columns, "pct")]
    variants = {"without_removal": (static, reduced), "with_removal": (static.join(removal), reduced.join(removal))}
    dynamic_file = stage_dir("dynamic", snap) / "features.parquet"
    dynamic = pd.read_parquet(dynamic_file).reindex(static.index).fillna(0) if dynamic_file.exists() else None
    params = json.loads((stage_dir("models", snap, label) / "report.json").read_text())["classifiers"]
    folds = label_free_folds(groups)
    # accounts labelled before any of their posts have empty features, so they are never training rows
    usable = ~features["no_activity_before_label"].fillna(False).astype(bool).to_numpy()
    configs = configurations()
    names = CLASSIFIER_NAMES + list(configs) + ["gold_target_stacked"] + (["forest_with_dynamic"] if dynamic is not None else [])
    held = {v: {n: pd.Series(np.nan, index=gold.index) for n in names} for v in variants}
    flags = {v: {n: pd.Series(np.nan, index=gold.index) for n in configs} for v in variants}
    kept = {v: {n: [] for n in configs} for v in variants}
    extension_probability = pd.Series(np.nan, index=gold.index)
    for f in sorted(folds.unique()):
        test = folds.eq(f).to_numpy()
        train_gold = gold[folds.reindex(gold.index).ne(f)]
        test_gold = gold.index[folds.reindex(gold.index).eq(f)]
        ext = Extension(method=method).fit(scores, train_gold, 1 / probability.reindex(train_gold.index), groups)
        y = ext.extended_labels(train_gold).to_numpy()
        extension_probability.loc[test_gold] = ext.probability.loc[test_gold]
        rows = ~test & usable
        ytr, gtr = y[rows], groups[rows].to_numpy()
        for v, (full, _) in variants.items():
            stacked = stacked_feature(ext.oof, "gold").to_frame()
            test_stacked = ext.probability.loc[test_gold].rename("x_combined_probability").to_frame()
            if v == "with_removal":
                stacked = stacked.join(removal["r_removed"], how="inner")
                test_stacked = test_stacked.join(removal["r_removed"])
            model = make_classifier("logistic", {"C": 1.0}).fit(
                stacked.loc[train_gold.index], train_gold,
                logisticregression__sample_weight=1 / probability.reindex(train_gold.index))
            held[v]["gold_target_stacked"].loc[test_gold] = positive_score(model, test_stacked)
            Xtr = full[rows]
            for name in CLASSIFIER_NAMES:
                model = make_classifier(name, params[f"{name}_pctsg"]["params"]).fit(Xtr, ytr)
                held[v][name].loc[test_gold] = positive_score(model, full.loc[test_gold])
            if dynamic is not None:
                both = full.join(dynamic)
                model = make_classifier("forest", params["forest_pctsg"]["params"]).fit(both[rows], ytr)
                held[v]["forest_with_dynamic"].loc[test_gold] = positive_score(model, both.loc[test_gold])
            for name, (selector, balance) in configs.items():
                pipe, threshold = fit_config(selector, balance, Xtr, ytr, gtr)
                p = pipe.predict_proba(full.loc[test_gold])[:, 1]
                held[v][name].loc[test_gold], flags[v][name].loc[test_gold] = p, p >= threshold
                kept[v][name].append(kept_features(pipe, list(full.columns)))
        print(f"outer fold {f} done, {len(test_gold)} held-out gold accounts, {int(gold.loc[test_gold].sum())} coordinated")

    ext = Extension(method=method).fit(scores, gold, 1 / probability, groups)
    y = ext.extended_labels(gold).to_numpy()[usable]
    g = groups.to_numpy()[usable]
    train, test = holdout(y, g)
    report = {"calibration_method": method, "settled_batches": run_gold.settled_batches(stage_dir("gold", snap)),
              "headline": "without_removal"}
    for v, (_, red) in variants.items():
        option_a = {"held_out_gold_accounts": int(len(gold)), "held_out_gold_coordinated": int(gold.sum()),
                    "ranking": {n: weighted_ranking(gold, s, probability) for n, s in held[v].items()}
                    | {"extension_probability": weighted_ranking(gold, extension_probability, probability)},
                    "flags": {n: weighted_flag(gold, s.astype(bool), probability) for n, s in flags[v].items()},
                    "removal_flag": weighted_flag(gold, removal["r_removed"].reindex(gold.index).astype(bool),
                                                  probability),
                    "features_kept_per_fold": {n: [len(k) for k in x] for n, x in kept[v].items()},
                    "features_kept_in_every_fold": {n: sorted(set.intersection(*map(set, x)))
                                                    for n, x in kept[v].items()}}
        red = red[usable]
        option_b = {"features": "profile, content and timing only" + (" with removal" if v == "with_removal" else ""),
                    "train": int(len(train)), "test": int(len(test)), "train_positive": int(y[train].sum()),
                    "test_positive": int(y[test].sum()), "results": {}}
        for name in CLASSIFIER_NAMES:
            option_b["results"][name] = select_and_test(name, red, y, g, train, test).test
        for name, (selector, balance) in configs.items():
            pipe, threshold = fit_config(selector, balance, red.iloc[train], y[train], g[train])
            p = pipe.predict_proba(red.iloc[test])[:, 1]
            flag = p >= threshold
            tp = int((flag & (y[test] == 1)).sum())
            option_b["results"][name] = summary(y[test], p) | {
                "precision": tp / flag.sum() if flag.any() else None,
                "recall": tp / y[test].sum() if y[test].any() else None,
                "features_kept": kept_features(pipe, list(red.columns))}
        print(f"option B {v} done")
        report[v] = {"option_a": option_a, "option_b": option_b}
    # the headline sits at the top level as well, where the earlier report kept it
    report |= report["without_removal"]
    out = stage_dir("extension", snap)
    (out / f"final_{method}.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report["option_a"]["ranking"], indent=2, default=float))


def main():
    """Run the chosen step."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        run_gold.ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    out = stage_dir("extension", snap)
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "scores":
        scores = base_scores(snap, args.label)
        scores.rename_axis("did").to_parquet(out / "base_scores.parquet")
        print(f"{scores.shape[1]} scores for {len(scores)} accounts written to {out}")
    elif args.step == "extend":
        extend(snap, args.label, args.method)
    else:
        final(snap, args.label, args.method)


if __name__ == "__main__":
    main()
