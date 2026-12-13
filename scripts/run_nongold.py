"""
The non-gold route: coordination scores built without any hand label, judged only against the gold labels.

Steps:
    build      positive-unlabelled correction of the removal classifier (Elkan and Noto 2008), the votes of every
               labelling function, the label model fitted on those votes (Ratner et al. 2017), and an end model,
               a random forest trained on the label model's labels, all scored out of fold over campaign groups
    evaluate   every score above, and every labelling function as a yes or no flag, against the settled gold
               labels, weighted to the population. Only batches named with --batches are read.

Output is data/processed/nongold/<snapshot>/.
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
from chorusrank.models.detectors import make_classifier, positive_score  # noqa: E402
from chorusrank.models.extension import weighted_brier  # noqa: E402
from chorusrank.models.nongold import (POSITIVE, LabelModel, elkan_noto, fit_weighted, labelling_functions,  # noqa: E402
                                       ripper_fires, summarize_functions)
from chorusrank.models.splits import grouped_folds  # noqa: E402
from chorusrank.paths import snapshot_name, stage_dir  # noqa: E402


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "evaluate"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--batches", default=None, help="comma-separated gold batches to read, every batch when omitted")
    return ap.parse_args()


def end_model(X: pd.DataFrame, p: pd.Series, groups: np.ndarray, usable: np.ndarray) -> pd.Series:
    """
    A random forest trained on the label model's labels, each account weighted by how sure the label model is,
    scored out of fold so no account is scored by a model trained on its own label.

    :param X: DataFrame, features
    :param p: Series, label model probability per account
    :param groups: numpy array, campaign groups
    :param usable: numpy array of bool, accounts with activity before their label, the only ones trained on
    :returns: Series, end model score per account
    """
    y = (p.to_numpy() > 0.5).astype(int)
    w = np.abs(2 * p.to_numpy() - 1) + 1e-3
    out = np.zeros(len(y))
    for fit_idx, held_idx in grouped_folds(y, groups):
        model = make_classifier("forest", {"min_samples_leaf": 10})
        fit_idx = fit_idx[usable[fit_idx]]
        fit_weighted(model, X.iloc[fit_idx], y[fit_idx], w[fit_idx])
        out[held_idx] = positive_score(model, X.iloc[held_idx])
    return pd.Series(out, index=X.index)


def build(snap: str) -> None:
    """
    Build every non-gold score and write them with the labelling function votes.

    :param snap: str, snapshot date
    """
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet").set_index("did")
    X = features[group_columns(features.columns, "pctsg")]
    # an account labelled before any of its posts is unlabelled here, since its features are empty
    usable = ~features["no_activity_before_label"].fillna(False).astype(bool).to_numpy()
    s = (features["y_strict"].eq(1).to_numpy() & usable).astype(int)
    groups = features["group"].astype(str).to_numpy()
    pu = elkan_noto(X, s, groups)
    print(f"positive-unlabelled correction done, c = {pu['c']:.3f}")
    ripper = ripper_fires(X, s, groups)
    comparisons = pd.read_parquet(stage_dir("comparisons", snap) / "accounts.parquet").set_index("did")
    timing = pd.read_parquet(stage_dir("significance", snap) / "accounts.parquet").set_index("did")
    L = labelling_functions(labels, features, comparisons, timing, ripper)
    model = LabelModel().fit(L)
    p = model.predict_proba(L)
    end = end_model(X, p, groups, usable)
    out = stage_dir("nongold", snap)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pu_g": pu["g"], "pu_corrected": pu["corrected"], "pu_weighted": pu["weighted"],
                  "label_model": p, "end_model": end}).rename_axis("did").to_parquet(out / "scores.parquet")
    L.rename_axis("did").to_parquet(out / "votes.parquet")
    report = {"pu_c": pu["c"], "pu_c_by_fold": pu["c_by_fold"], "removed": int(s.sum()), "accounts": int(len(s)),
              "pu_estimated_positives": float(pu["corrected"].sum()),
              "pu_estimated_share": float(pu["corrected"].mean()),
              "label_model_prior": model.pi_, "label_model_estimated_share": float(p.mean()),
              "label_model_positive_at_half": int((p > 0.5).sum()),
              "functions": summarize_functions(L).to_dict(orient="index"),
              "function_accuracies": model.accuracies().to_dict(orient="index")}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict)}, indent=2, default=float))


def evaluate(snap: str) -> None:
    """
    Every non-gold score and labelling function against the settled gold labels.

    :param snap: str, snapshot date
    """
    out = stage_dir("gold", snap)
    settled = run_gold.settled_batches(out)
    if not settled:
        raise SystemExit("no settled gold batch")
    key = run_gold.load_key(out, settled)
    acc = key[key["kind"] == "account"].join(run_gold.settled_labels(out, settled, "accounts").rename("final"),
                                              how="inner")
    acc = run_gold.drop_excluded(acc[acc["final"] != "UNCERTAIN"], snap)
    gold = acc["final"] == "INAUTHENTIC_COORDINATED"
    p = acc["inclusion_probability"]
    did = acc["id"]
    ng = stage_dir("nongold", snap)
    scores = pd.read_parquet(ng / "scores.parquet")
    votes = pd.read_parquet(ng / "votes.parquet")
    removal_model = pd.read_parquet(stage_dir("models", snap, "y_strict") / "all_scores.parquet").set_index("did")["score"]
    scores = scores.join(removal_model.rename("removal_classifier"))
    aligned = scores.reindex(did).set_axis(acc.index)
    report = {"settled_batches": settled, "gold_accounts": int(len(gold)), "gold_coordinated": int(gold.sum()),
              "ranking": {c: weighted_ranking(gold, aligned[c], p) for c in aligned},
              "brier": {c: weighted_brier(gold.astype(int).to_numpy(), aligned[c].fillna(0).to_numpy(), 1 / p.to_numpy())
                        for c in ["pu_corrected", "label_model"]},
              "functions_as_flags": {c: weighted_flag(gold, votes[c].reindex(did).set_axis(acc.index).eq(POSITIVE), p)
                                     for c in votes},
              "label_model_as_flag": weighted_flag(gold, aligned["label_model"].gt(0.5), p)}
    (ng / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


def main():
    """Run the chosen step."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    if args.batches:
        run_gold.ONLY_BATCHES = {int(b) for b in args.batches.split(",")}
    build(snap) if args.step == "build" else evaluate(snap)


if __name__ == "__main__":
    main()
