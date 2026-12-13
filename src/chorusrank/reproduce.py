"""
Run the whole analysis on the frozen snapshot, step by step, with the same commands a terminal would use.

    uv run python -m chorusrank.reproduce              every step in order
    uv run python -m chorusrank.reproduce --list       list the steps and stop
    uv run python -m chorusrank.reproduce --from models

Each step reads the outputs of the earlier steps from data/processed/<step>/<snapshot>/ and writes its own.
notebooks/reproduce.ipynb runs the same steps from this list. The gold set steps need the settled
hand-label files in data/processed/gold/<snapshot>/, which come with the snapshot archive, and are skipped with a
message when those files are missing. The prospective test reuses the follow-up export named in FOLLOWUP, which
also comes with the archive, so no database access is needed.
"""

from __future__ import annotations

import argparse
import os
import runpy
import subprocess
import sys
import time

from .paths import ROOT, snapshot_name, stage_dir

FOLLOWUP = "2026-12-10"
# gold batches the results use, set CHORUSRANK_GOLD_BATCHES to 1,2,3,4,5 once every batch is settled, and any
# batch asked for that is not settled stops the run
GOLD_BATCHES = os.environ.get("CHORUSRANK_GOLD_BATCHES", "1,2")

STEPS = [
    ("preprocess", "Clean the raw collections into posts, links, interactions, labels and accounts.",
     [["-m", "chorusrank.preprocess"]]),
    ("similarity", "Find near-duplicate posts with MinHash and locality-sensitive hashing.",
     [["scripts/run_similarity.py"]]),
    ("graph", "Build the co-activity graph at four time windows and find Louvain communities.",
     [["scripts/run_graph.py"]]),
    ("significance", "Test every near-duplicate cluster for tighter timing than chance.",
     [["scripts/run_significance.py"]]),
    ("features", "Build the account features in five groups.",
     [["scripts/run_features.py"]]),
    ("after_label", "Count the records made after an account's first label that still reach the similarity and graph features.",
     [["scripts/run_after_label.py"]]),
    ("models", "Train and test the classifiers, detectors and rules on the main label.",
     [["scripts/run_models.py"]]),
    ("propagation", "Spread classifier scores over the co-activity graph.",
     [["scripts/run_propagation.py"]]),
    ("comparisons", "Run CooRnet, the Rodriguez Farres rule and SybilHunter for comparison.",
     [["scripts/run_comparisons.py"]]),
    ("field_standard", "Describe the groups each unsupervised route found and their removal rate.",
     [["scripts/run_field_standard.py"]]),
    ("clustering", "Cluster accounts by their features with k-means, DBSCAN and agglomerative clustering, chosen without labels.",
     [["scripts/run_clustering.py", "build"]]),
    ("findings", "Removal rate by coordination evidence, results by records, plain against grouped splits.",
     [["scripts/run_insights.py"]]),
    ("dynamic", "Cut the co-activity graph into daily slices, follow its communities, and test the dynamic features.",
     [["scripts/run_dynamic.py", "build"], ["scripts/run_dynamic.py", "compare"],
      ["scripts/run_dynamic.py", "build", "--version", "text_5_minutes"],
      ["scripts/run_dynamic.py", "compare", "--version", "text_5_minutes"],
      ["scripts/run_dynamic.py", "build", "--version", "text_same_day"],
      ["scripts/run_dynamic.py", "compare", "--version", "text_same_day"]]),
    ("nongold", "Score coordination without hand labels, by positive-unlabelled correction and a label model.",
     [["scripts/run_nongold.py", "build"]]),
    ("other_labels", "Train and test the models for the other three label definitions.",
     [["scripts/run_models.py", "--label", y] for y in ("y_sustained", "y_coord", "y_broad")]
     + [["scripts/run_models.py", "--label", "y_strict", "--unknown", "drop"]]),
    ("gold", "Gold set agreement, pair model, propagation with its weights, evaluation, pair communities.",
     [["scripts/run_gold.py", "score", "--batches", GOLD_BATCHES],
      ["scripts/run_gold.py", "pairs", "--batches", GOLD_BATCHES], ["scripts/run_propagation.py"],
      ["scripts/run_gold.py", "evaluate", "--batches", GOLD_BATCHES], ["scripts/run_pair_communities.py"],
      ["scripts/run_gold.py", "links", "--batches", GOLD_BATCHES],
      ["scripts/run_field_standard.py", "--gold", "--batches", GOLD_BATCHES],
      ["scripts/run_dynamic.py", "gold", "--batches", GOLD_BATCHES],
      ["scripts/run_dynamic.py", "gold", "--version", "text_5_minutes", "--batches", GOLD_BATCHES],
      ["scripts/run_dynamic.py", "gold", "--version", "text_same_day", "--batches", GOLD_BATCHES],
      ["scripts/run_clustering.py", "gold", "--batches", GOLD_BATCHES],
      ["scripts/run_nongold.py", "evaluate", "--batches", GOLD_BATCHES]]),
    ("extension", "Extend the gold labels to every account, then the final models, Option A and Option B.",
     [["scripts/run_extension.py", "scores"], ["scripts/run_extension.py", "extend", "--batches", GOLD_BATCHES],
      ["scripts/run_extension.py", "final", "--batches", GOLD_BATCHES]]),
    ("errors", "Error cases and calibration of the selected classifier.",
     [["scripts/run_errors.py"]]),
    ("prospective", "Check the frozen scores against accounts removed after the snapshot.",
     [["scripts/run_prospective.py", "--followup", FOLLOWUP]]),
    ("tests", "Check the from-scratch algorithms against reference libraries.",
     [["-m", "pytest", "-q"]]),
]


def step_names() -> list[str]:
    """
    Names of the steps in order.

    :returns: list of str, step names
    """
    return [name for name, _, _ in STEPS]


def missing_inputs(name: str, snap: str) -> str | None:
    """
    Why a step cannot run with the files present, or None when it can.

    :param name: str, step name
    :param snap: str, snapshot date
    :returns: str or None, reason the step is skipped
    """
    gold = stage_dir("gold", snap)
    if name in ("gold", "extension") and not (gold / "adjudication.xlsx").exists():
        return f"no settled gold labels in {gold}"
    if name == "prospective" and not (ROOT / "data" / "followup" / FOLLOWUP / "manifest.json").exists():
        return f"no follow-up export in data/followup/{FOLLOWUP}"
    return None


def run_step(name: str, snap: str | None = None) -> float:
    """
    Run every command of one step, stopping at the first failure.

    :param name: str, step name
    :param snap: str or None, snapshot date, the latest when None
    :returns: float, seconds taken, 0 when the step was skipped
    """
    snap = snapshot_name(snap)
    _, description, commands = next(s for s in STEPS if s[0] == name)
    print(f"== {name}: {description}", flush=True)
    reason = missing_inputs(name, snap)
    if reason:
        print(f"   skipped, {reason}", flush=True)
        return 0.0
    start = time.time()
    for args in commands:
        print(">", " ".join(args), flush=True)
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    took = time.time() - start
    print(f"   {name} took {took / 60:.1f} minutes", flush=True)
    return took


def run_in_python(script: str, *args: str) -> None:
    """
    Run one pipeline script inside this Python process, as if it were started with its arguments, so a
    notebook can run every step through imports alone.

    :param script: str, path of the script from the repository root, a module name after -m, or pytest
    :param args: str, the script's arguments
    """
    old_argv, old_dir = sys.argv, os.getcwd()
    os.chdir(ROOT)
    try:
        if script == "pytest":
            import pytest

            if pytest.main(list(args)) != 0:
                raise RuntimeError("some tests failed")
        elif script == "-m":
            sys.argv = [args[0], *args[1:]]
            runpy.run_module(args[0], run_name="__main__", alter_sys=True)
        else:
            sys.argv = [script, *args]
            sys.path.insert(0, str(ROOT / "scripts"))
            runpy.run_path(str(ROOT / script), run_name="__main__")
    finally:
        sys.argv = old_argv
        os.chdir(old_dir)


def main():
    """Run the chosen steps in order and print the time each took."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=step_names(), help="start at this step")
    ap.add_argument("--only", choices=step_names(), help="run this step only")
    ap.add_argument("--list", action="store_true", help="list the steps and stop")
    args = ap.parse_args()
    if args.list:
        for name, description, commands in STEPS:
            print(f"{name:14s} {description}")
            for c in commands:
                print(" " * 15 + "uv run python " + " ".join(c))
        return
    names = step_names()
    if args.only:
        names = [args.only]
    elif args.start:
        names = names[names.index(args.start):]
    times = {name: run_step(name) for name in names}
    print("done, minutes per step:", {k: round(v / 60, 1) for k, v in times.items()})


if __name__ == "__main__":
    main()
