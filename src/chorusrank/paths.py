"""
Where the processed outputs live. Every stage writes to data/processed/<stage>/<snapshot>/, plus a folder
named after its settings when a stage can run with several settings. The environment variable CHORUSRANK_DATA
replaces data/ with another folder, which is how the guided notebook runs on the committed sample.
"""

from __future__ import annotations

from pathlib import Path

from . import snapshot

ROOT = snapshot.ROOT
PROCESSED = snapshot.DATA / "processed"
FIGURES = ROOT / "figures"
SIMILARITY_RUN = "char5_t0.6"
GRAPH_RUN = "w300_all_nd-link-target"


def snapshot_name(snap: str | None = None) -> str:
    """
    Snapshot folder name, the latest snapshot when none is given.

    :param snap: str or None, snapshot date
    :returns: str, snapshot date
    """
    return snap or snapshot.latest_snapshot().name


def stage_dir(stage: str, snap: str | None = None, run: str | None = None) -> Path:
    """
    Output folder of one stage.

    :param stage: str, stage name such as pp, similarity, graph, significance, features, models
    :param snap: str or None, snapshot date, the latest when None
    :param run: str or None, settings folder inside the stage
    :returns: Path, folder
    """
    path = PROCESSED / stage / snapshot_name(snap)
    return path / run if run else path
