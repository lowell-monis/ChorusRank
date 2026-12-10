"""
Error analysis and calibration of the selected classifier on the locked test set.

The 10 highest scored test accounts Bluesky did not remove are the false positives to read, and the 10
lowest scored removed test accounts are the false negatives. Each case is written with its handle, score,
a few telling features, and its first posts, so reasons can be coded by hand. The file holds real handles, so
it stays in data/processed, out of git.

Calibration asks whether a score of 0.3 means about 30 percent of such accounts are removed. Test accounts
are split into 10 equal-sized bins by score, and each bin's mean score is compared with its removal rate.
The Brier score is the mean squared gap between score and outcome, lower is better.

Output is data/processed/models/<snapshot>/<label>/errors.json and error_cases.csv.
"""

import argparse
import json

import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from chorusrank.paths import snapshot_name, stage_dir

CASE_FEATURES = ["t_records", "p_age_days_at_first_post", "p_followers", "p_custom_domain", "p_self_declared_bot",
                 "c_telegram_rate", "c_urls_per_post", "s_shared_post_share", "g_in_graph"]


def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--label", default="y_strict")
    ap.add_argument("--cases", type=int, default=10)
    return ap.parse_args()


def cases(test: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    The highest scored negatives and the lowest scored positives.

    :param test: DataFrame, test accounts with y and score
    :param n: int, cases of each kind
    :returns: DataFrame, cases with an error column
    """
    fp = test[test["y"] == 0].nlargest(n, "score").assign(error="false_positive")
    fn = test[test["y"] == 1].nsmallest(n, "score").assign(error="false_negative")
    return pd.concat([fp, fn])


def first_posts(posts: pd.DataFrame, dids, k: int = 3) -> pd.Series:
    """
    The first k post texts of each account joined into one string.

    :param posts: DataFrame, preprocessed posts with did, created_ts, text
    :param dids: list, accounts
    :param k: int, posts per account
    :returns: Series, joined texts indexed by did
    """
    p = posts[posts["did"].isin(dids)].sort_values("created_ts").groupby("did").head(k)
    return p.groupby("did")["text"].agg(lambda t: " || ".join(str(x)[:200] for x in t))


def main():
    """Write the error cases and the calibration of the selected classifier."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    run = stage_dir("models", snap, args.label)
    report = json.loads((run / "report.json").read_text())
    column = f"{report['best_classifier']}_pctsg"
    test = pd.read_parquet(run / "test_predictions.parquet")[["did", "y", column]].rename(columns={column: "score"})

    prob, mean_score = calibration_curve(test["y"], test["score"], n_bins=10, strategy="quantile")
    out = {"model": column, "test_accounts": len(test), "removed": int(test["y"].sum()),
           "brier_score": brier_score_loss(test["y"], test["score"]),
           "brier_score_of_base_rate": brier_score_loss(test["y"], [test["y"].mean()] * len(test)),
           "calibration_bins": [{"mean_score": s, "removal_rate": p} for s, p in zip(mean_score, prob)]}

    c = cases(test, args.cases)
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    pp = stage_dir("pp", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet").set_index("did")
    labels = pd.read_parquet(pp / "labels.parquet").set_index("did")
    posts = pd.read_parquet(pp / "posts.parquet", columns=["did", "created_ts", "text"])
    c = c.join(accounts[["profile_handle", "description"]], on="did").join(features[CASE_FEATURES], on="did")
    c = c.join(labels[["label_state"]], on="did").assign(first_posts=c["did"].map(first_posts(posts, c["did"])))
    c["profile_link"] = "https://bsky.app/profile/" + c["did"]
    c.to_csv(run / "error_cases.csv", index=False)
    out["cases"] = c["error"].value_counts().to_dict()
    (run / "errors.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "calibration_bins"}, indent=2, default=float))
    for b in out["calibration_bins"]:
        print(round(b["mean_score"], 3), round(b["removal_rate"], 3))


if __name__ == "__main__":
    main()
