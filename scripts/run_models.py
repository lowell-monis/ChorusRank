"""
Train and test the account models and write every result to data/processed/models/<snapshot>/<label>.
With --unknown drop, accounts whose label is unknown are left out and results go to <label>_known_only.

1. One grouped test split is set aside. Settings are chosen inside the training accounts only.
2. The four classifiers are compared on all features and on profile features alone, the usual baseline.
   RIPPER's learned rules are written out in plain words, since they double as explanations.
3. Feature groups are added one at a time to the best classifier, and each group is also tried alone.
4. Anomaly detectors and the two rules are scored on the same test accounts.
5. The best classifier is trained on two time slices or topic families and tested on the third. Campaign
   groups with members in the tested slice are left out of training.
6. Every account gets an out-of-fold score, used for error analysis and the prototype.
"""

import argparse
import json

import numpy as np
import pandas as pd

from chorusrank.features import group_columns
from chorusrank.models.rules import rules_in_words
from chorusrank.models import (
    CLASSIFIERS, Detector, at_threshold, best_f1_threshold, holdout, importance, leave_one_out, make_classifier,
    out_of_fold, positive_score, select_and_test, target, test_scores,
)
from chorusrank.paths import snapshot_name, stage_dir

FEATURE_SETS = ["p", "c", "t", "s", "g", "pc", "pct", "pcts", "pctsg"]
RULES = {"sync_rule_20min": "s_sync_rule", "near_duplicate_member": "s_shared_post_share"}


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict", choices=["y_strict", "y_sustained", "y_coord", "y_broad"])
    ap.add_argument("--unknown", default="negative", choices=["negative", "drop"],
                    help="treat accounts with unknown labels as negative, or drop them")
    return ap.parse_args()


def compact(fitted) -> dict:
    """
    Report entry of one fitted model.

    :param fitted: Fitted, trained model
    :returns: dict, settings, validation and test measures
    """
    return {"params": fitted.params, "validation_average_precision": fitted.validation_ap,
            "threshold": fitted.threshold, "test": fitted.test}


def main():
    """Run every experiment and write results, predictions, and importances."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    full = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    table = target(full, args.label, args.unknown)
    features = group_columns(table.columns, "pctsg")
    X, y, groups = table[features], table["y"].to_numpy(), table["group"].to_numpy()
    train, test = holdout(y, groups)
    report = {"snapshot": snap, "label": args.label, "unknown_labels": args.unknown,
              "split": {"train": int(len(train)), "test": int(len(test)), "train_positives": int(y[train].sum()),
                        "test_positives": int(y[test].sum()), "shared_groups": len(set(groups[train]) & set(groups[test]))}}

    print("classifiers")
    report["classifiers"] = {}
    fitted = {}
    for name in CLASSIFIERS:
        for fs in ("p", "pctsg"):
            f = select_and_test(name, X[group_columns(features, fs)], y, groups, train, test)
            fitted[(name, fs)] = f
            report["classifiers"][f"{name}_{fs}"] = compact(f)
            print(f"  {name} {fs} validation {f.validation_ap:.3f} test {f.test['average_precision']:.3f}")
    report["ripper_rules"] = {fs: {"rules": rules_in_words(fitted[("ripper", fs)].model),
                                   "raw": [[list(c) for c in r] for r in fitted[("ripper", fs)].model.rules]}
                              for fs in ("p", "pctsg")}
    best = max(CLASSIFIERS, key=lambda n: fitted[(n, "pctsg")].validation_ap)
    report["best_classifier"] = best

    print("feature groups")
    report["feature_groups"] = {}
    for fs in FEATURE_SETS:
        f = fitted.get((best, fs)) or select_and_test(best, X[group_columns(features, fs)], y, groups, train, test)
        fitted[(best, fs)] = f
        report["feature_groups"][fs] = compact(f)
        print(f"  {fs} test {f.test['average_precision']:.3f}")

    print("detectors and rules")
    report["detectors"] = {}
    base = group_columns(features, "pct")
    for kind in Detector.KINDS:
        detector = Detector(kind).fit(X.iloc[train][base])
        score = detector.score(X.iloc[test][base])
        cut = best_f1_threshold(y[train], detector.score(X.iloc[train][base]))
        report["detectors"][kind] = test_scores(y[test], score, groups[test]) | {
            "threshold": cut, "at_validation_threshold": at_threshold(y[test], score, cut)}
    report["rules"] = {}
    for name, col in RULES.items():
        flag = (X.iloc[test][col].fillna(0).to_numpy() > 0).astype(float)
        report["rules"][name] = test_scores(y[test], X.iloc[test][col].to_numpy(), groups[test]) | {
            "at_validation_threshold": at_threshold(y[test], flag, 1.0)}

    print("slices")
    report["slices"] = {}
    for col in ("time_slice", "family"):
        for name, tr, te in leave_one_out(table[col].to_numpy(), groups):
            if y[te].sum() < 3 or y[tr].sum() < 10:
                continue
            f = select_and_test(best, X, y, groups, tr, te, intervals=False)
            report["slices"][name] = {"train_accounts": int(len(tr)), "train_positives": int(y[tr].sum()), "test": f.test}
            print(f"  {name} test {f.test['average_precision']:.3f} with {int(y[te].sum())} positives")

    print("out-of-fold scores and importance")
    main_model = fitted[(best, "pctsg")]
    oof = out_of_fold(best, main_model.params, X, y, groups)
    imp = importance(main_model, X.iloc[test], y[test])

    out = stage_dir("models", snap, args.label if args.unknown == "negative" else f"{args.label}_known_only")
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame({"did": table.index[test], "y": y[test]})
    for (name, fs), f in fitted.items():
        preds[f"{name}_{fs}"] = f.test_score
    preds.to_parquet(out / "test_predictions.parquet", index=False)
    pd.DataFrame({"did": table.index, "y": y, "score": oof, "group": groups,
                  "in_test": np.isin(np.arange(len(y)), test)}).to_parquet(out / "scores.parquet", index=False)
    imp.to_parquet(out / "importance.parquet", index=False)
    # a score for every account, for the gold set and the prototype: out-of-fold for labelled accounts, and
    # for accounts left out with --unknown drop, the selected model refitted on all labelled accounts, which
    # never saw them
    rest = full.index.difference(table.index)
    every = pd.DataFrame({"did": table.index, "score": oof, "y": y, "scored_by": "out_of_fold"})
    if len(rest):
        model = make_classifier(best, main_model.params).fit(X, y)
        extra = pd.DataFrame({"did": rest, "score": positive_score(model, full.loc[rest, features]),
                              "y": np.nan, "scored_by": "refit_on_labelled"})
        every = pd.concat([every, extra], ignore_index=True)
    every.to_parquet(out / "all_scores.parquet", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
