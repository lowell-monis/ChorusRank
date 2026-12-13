"""
Run near-duplicate detection on the preprocessed snapshot and write clusters, pairs, signatures, and a
validation report to data/processed/similarity/<snapshot>/, or to a folder named after the settings inside it
when they differ from the main ones.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chorusrank.similarity import SimilarityConfig, run, s_curve
from chorusrank.similarity.validate import band_grid
from chorusrank.paths import snapshot_name, stage_dir



def parse_args():
    """
    Command line options.

    :returns: argparse.Namespace, parsed options
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--shingle", choices=["char", "word"], default="char")
    ap.add_argument("--k", type=int, default=None, help="5 for char and 3 for word when omitted")
    ap.add_argument("--no-validate", action="store_true")
    return ap.parse_args()


def write_outputs(out: Path, res, posts_meta, report: dict) -> None:
    """
    Save one run to disk.

    :param out: Path, output folder
    :param res: SimilarityResult, run output
    :param posts_meta: DataFrame, did, handle, ts, query_tag indexed by event_id
    :param report: dict, stats and validation
    """
    out.mkdir(parents=True, exist_ok=True)
    res.posts.join(posts_meta, on="event_id").to_parquet(out / "posts.parquet", index=False)
    res.texts.to_parquet(out / "texts.parquet", index=False)
    res.pairs.to_parquet(out / "pairs.parquet", index=False)
    np.save(out / "signatures.npy", res.signatures)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def main():
    """Load the snapshot, run near-duplicate detection, validate it, and write the outputs."""
    args = parse_args()
    snap = snapshot_name(args.snapshot)
    posts = pd.read_parquet(stage_dir("clean", snap) / "posts.parquet",
                            columns=["event_id", "did", "handle", "ts", "query_tag", "norm_text", "n_content_tokens", "similarity_eligible"])
    posts = posts[posts["similarity_eligible"]]
    cfg = SimilarityConfig(shingle=args.shingle, k=args.k or (5 if args.shingle == "char" else 3), threshold=args.threshold)

    res = run(posts, cfg)
    bands, rows = cfg.band_layout()
    grid = np.linspace(0, 1, 101)
    report = {
        "snapshot": snap,
        "stats": res.stats,
        "s_curve": {"s": grid.round(2).tolist(), "p": s_curve(grid, bands, rows).round(4).tolist()},
    }
    if not args.no_validate:
        report["validation"] = band_grid(res.signatures, res.shingle_sets, cfg.threshold)

    setting = f"{cfg.shingle}{cfg.k}_t{cfg.threshold}"
    # the main setting writes to the snapshot folder, any other to a folder named after it
    out = stage_dir("similarity", snap, None if setting == "char5_t0.6" else setting)
    write_outputs(out, res, posts.set_index("event_id")[["did", "handle", "ts", "query_tag"]], report)
    print(json.dumps({k: v for k, v in report.items() if k != "s_curve"}, indent=2, default=str))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
