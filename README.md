# ChorusRank

ChorusRank detects coordinated groups of accounts on Bluesky in posts about cryptocurrency scams. Coordinated accounts post the same or nearly the same text, links or replies at nearly the same time.

The pipeline finds near-duplicate posts with MinHash and locality-sensitive hashing. It links accounts that post the same thing within five minutes of each other, splits the resulting graph into communities with Louvain, and tests whether each group posts closer in time than chance. It then scores every account with classifiers and spreads those scores over the graph. MinHash, locality-sensitive hashing, Louvain and the score spreading are written from scratch and checked against reference libraries in `tests/`.

## Setup

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lowell-monis/ChorusRank
cd ChorusRank
uv sync --extra dev
```

## Running

`notebooks/reproduce.ipynb` runs the pipeline on the sample in `sample_data/`, which takes about fifteen minutes and needs no download. In the sample, every account name is replaced by a code and every word of every post by a made-up word, so no post can be read or traced to its author.

```bash
uv run jupyter lab notebooks
```

The full data is not in the repository, because it holds real account names and post text. With the data archive unpacked into `data/`, one command reruns every step:

```bash
uv run python -m chorusrank.reproduce
```

The detailed results and the report's figures are in `notebooks/report_analysis.ipynb`.

## Tests

```bash
uv run pytest -q
```

## Layout

```
src/chorusrank/
    snapshot.py        export and load the frozen snapshot
    preprocess/        cleaning, text normalisation, links, interactions, labels
    similarity/        shingles, MinHash, locality-sensitive hashing, clusters
    graph/             co-activity graph, Louvain, timing test, propagation, dynamic graph
    features/          account features in five groups
    models/            classifiers, anomaly detectors, clustering, splits, measures
    gold.py            gold set sampling, evidence packs, agreement
    reproduce.py       runs every step in order
scripts/               one script per analysis step
notebooks/             the guided run and the detailed results
tests/                 tests of the from-scratch methods and the evaluation code
```
