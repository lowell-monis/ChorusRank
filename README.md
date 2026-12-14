# ChorusRank

ChorusRank looks for Bluesky accounts that act together. It groups posts that are copies or near-copies of each other, links two accounts when they post the same text, link or reply target within five minutes, and splits the linked accounts into communities. A timing test checks whether each group posted closer together than chance would allow. Classifiers score every account, and ChorusRank then passes those scores along the links, so an account tied to high-scoring partners moves up the ranking. The near-duplicate search (MinHash with locality-sensitive hashing), the Louvain community detection and the score passing are written from scratch, and `tests/` checks them against reference libraries.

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
