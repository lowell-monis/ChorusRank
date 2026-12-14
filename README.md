# ChorusRank

ChorusRank detects coordinated groups of accounts on Bluesky in posts about cryptocurrency scams. Coordinated accounts post the same or nearly the same text, links or replies at nearly the same time.

The pipeline finds near-duplicate posts with MinHash and locality-sensitive hashing, which compare short summaries of each post so that every pair need not be checked. It links accounts that post the same thing within five minutes of each other, splits the resulting graph into communities with the Louvain method, which groups accounts that are more linked to each other than to the rest, and tests whether each group posts closer in time than chance. It then scores every account with classifiers and spreads those scores over the graph. MinHash, locality-sensitive hashing, Louvain and the score spreading are written from scratch and checked against reference libraries in `tests/`.

## Setup

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). Every command below is the same on macOS, Linux and Windows PowerShell.

```bash
git clone https://github.com/lowell-monis/ChorusRank
cd ChorusRank
uv sync --extra dev
```

## Running

`notebooks/reproduce.ipynb` runs the pipeline on the sample in `sample_data/` and needs no download. Open it with

```bash
uv run jupyter lab notebooks
```

The full data is not in the repository, because it holds real account names and post text. With the data archive unpacked into `data/`, one command reruns every step:

```bash
uv run python -m chorusrank.reproduce
```

The detailed results and the report's figures are in `notebooks/report_analysis.ipynb`.

## Sample data

The sample holds 3,361 of the 32,187 accounts, chosen so that copied posts, co-activity links and removals survive. It keeps every group of linked accounts that contains a removed account, the 15 largest groups, and 2,000 other accounts drawn at random with seed 881. It is made from the processed data by `src/chorusrank/sample.py` and changed as follows.

- Every account identifier and handle is replaced by a salted hash. The salt is random and not stored, so the hashes cannot be reversed.
- Every word of every post is replaced by a made-up word of the same length and capitalisation. The same word always becomes the same made-up word, so copied posts remain copies, but no post can be read or searched for.
- Domains and hashtags used by at least 20 accounts are kept. The rest of every link and every other hashtag is hashed.
- Bios, display names, websites and the hand labels are not copied.
- Counts, times and status checks are kept, so the features can be computed.

After writing, the code searches the sample for any original account identifier, handle or post word of seven letters or more.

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
