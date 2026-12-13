# ChorusRank

Finding coordinated groups of accounts on Bluesky. Coordinated accounts post the same or nearly the same
text, links, or replies at nearly the same time. ChorusRank finds near-duplicate posts with MinHash and
locality sensitive hashing, links accounts that post the same thing within minutes into a co-activity graph,
splits that graph into communities with Louvain, tests whether each group's timing is tighter than chance,
and scores every account with classifiers trained on Bluesky takedowns.

MinHash, locality sensitive hashing, and Louvain are written from scratch and checked against reference
libraries in `tests/`.

## Setup

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/) are needed.

```bash
uv sync --extra dev
```

## Data

The analysis never reads the live database. It reads a frozen snapshot in `data/snapshot/<date>/`, three
Parquet files (`events`, `profiles`, `status_history`) and a `manifest.json` with row counts, export time, and
the code version. The results in the report use the snapshot `2026-12-06`.

There are two ways to get it. The simpler is to download the snapshot archive (link in the report appendix) and
unpack it so that `data/snapshot/2026-12-06/manifest.json` exists. The other, for anyone with read access to the
project's MongoDB database, is to put `MONGO_URI=...` in a `.env` file and rebuild the snapshot from the live
database, cut at the moment the original was exported.

```bash
uv run python -m chorusrank.snapshot export --date 2026-12-06 --before 2026-12-06T17:49:07.505791+00:00
uv run python scripts/backfill_repost_times.py
```

The cut keeps exactly the posts, profiles, and accounts of the original and rewinds every account's status
history to that moment. A few values the collector kept updating cannot be rewound, such as about 30 posts
deleted since then and like counts, so a handful of numbers may differ slightly. The number of status checks
before the cut is estimated, which only matters for accounts first checked within about two days of it. Without `--before` the export
takes everything collected so far.

## Reproduce the results

The quickest route needs nothing beyond a fresh clone. `notebooks/reproduce.ipynb` runs the real pipeline on a
small sample of 3,361 accounts stored in `sample_data/`, in about fifteen minutes, and then shows the full results
from the summaries in `results/`. In the sample every account identifier and handle is a salted hash and every
word of every post is replaced by a made-up word of the same length, so no post can be read or traced to its
author (`src/chorusrank/sample.py`). Setting the environment variable `CHORUSRANK_DATA` to a folder points every
step at that folder instead of `data/`, which is how the notebook uses the sample.

To rerun everything on the full snapshot, run the steps below in order. Each step reads
the previous step's output from `data/processed/<step>/<snapshot>/` and writes its own.

| step | command | output |
|---|---|---|
| clean the raw data | `uv run python -m chorusrank.preprocess` | posts, links, interactions, labels, accounts |
| near-duplicate search | `uv run python scripts/run_similarity.py` | near-duplicate clusters and a recall check |
| co-activity graph and communities | `uv run python scripts/run_graph.py` | edges at 60 s, 5 min, 1 h, 24 h, and Louvain communities |
| timing test | `uv run python scripts/run_significance.py` | p- and q-values per cluster, the 20 minute rule baseline |
| account features | `uv run python scripts/run_features.py` | one row per account, five feature groups |
| after-label count | `uv run python scripts/run_after_label.py` | how many posts, links, tags and interactions made after an account's first label still reach the similarity and graph features |
| models | `uv run python scripts/run_models.py` | test results, slice results, out-of-fold scores |
| propagation | `uv run python scripts/run_propagation.py` | classifier scores spread over the co-activity graph, with links weighted by the co-activity weight or by a pair model that judges whether two linked accounts belong together |
| findings | `uv run python scripts/run_insights.py` | removal rate by coordination evidence, results by records per account, plain against grouped splits |
| errors and calibration | `uv run python scripts/run_errors.py` | the 10 worst false positives and false negatives on the test set, calibration bins, Brier score |
| prospective test | `uv run python scripts/run_prospective.py` | exports the live database to `data/followup/<date>/` and checks the frozen scores against accounts removed after the snapshot |
| field-standard groups | `uv run python scripts/run_field_standard.py`, then with `--gold --batches 1,2` once gold labels are settled | the groups CooRnet, the Rodríguez Farrés rule and the timing test found without labels, their sizes and removal rates, and their gold result once gold labels are settled |
| feature clustering | `uv run python scripts/run_clustering.py build`, then `gold --batches 1,2` once gold labels are settled | accounts clustered by their features alone with k-means, DBSCAN and agglomerative clustering, the number of clusters or DBSCAN's radius chosen without labels, and each clustering compared with the removal labels and the gold labels |
| dynamic graph | `uv run python scripts/run_dynamic.py build`, then `compare`, then `gold --batches 1,2` once gold labels are settled | the co-activity graph cut into daily slices, its communities followed from day to day with their births, merges, splits and deaths, a dynamic feature group per account, the selected classifier with and without that group, and removal and gold rates by how long an account's community lasted |
| scores without hand labels | `uv run python scripts/run_nongold.py build`, then `evaluate --batches 1,2` once gold labels are settled | the removal classifier corrected for unlabelled positives (Elkan and Noto), and a label model that combines every rule's vote (weak supervision), both measured only against the gold labels |
| gold set | `uv run python scripts/run_gold.py sample`, then label, then `score`, `pairs`, rerun propagation, `evaluate` and `links`, each with `--batches 1,2` | evidence packs for two annotators, then kappa and weighted results, then a pair model trained on the settled clusters, then the pipeline measured against the gold labels, then the pair model trained and tested on gold-labelled co-activity links, see `config/labeling_rubric.md` |
| gold-extended labels | `uv run python scripts/run_extension.py scores`, then `extend` and `final` with `--batches 1,2` | every model calibrated on the gold labels and combined into extended labels for every account, then the final models measured on held-out gold accounts (Option A) and on the extended labels (Option B), with feature selection and class imbalance methods compared |

Step 1 also uses repost times recovered by `scripts/backfill_repost_times.py`, which queries public Bluesky
servers. Its output is included in the snapshot archive. When rebuilding the snapshot from the database, run
it once after the export.

## Figures

Every figure in the report is made in one of two notebooks in `notebooks/` and saved to `figures/` under a name that says what it shows.

| notebook | contents |
|---|---|
| `reproduce` | runs the pipeline on the committed sample, then the full results from `results/`: label counts, every method on the locked test set, decisions against baselines, later removals, published detectors and the gold set |
| `report_analysis` | supporting analyses: timestamps, near-duplicate search, the co-activity graph, the timing test, feature groups, importance, RIPPER rules, hold-out slices, findings, network drawings, label noise, calibration, propagation variants and the pair model |

The earlier one-topic notebooks, the one-off collection checks and the collector's container files are kept in
`archive/`, which nothing in the analysis reads.

```bash
uv run jupyter lab notebooks
```

## Prototype

A small web app to look up an account's score and evidence, or browse near-duplicate clusters in tight sync.
It reads the outputs of steps 1 to 7.

```bash
uv run streamlit run app/streamlit_app.py
```

## Tests

```bash
uv run pytest -q
```

## Layout

```
src/chorusrank/
    snapshot.py        export and load the frozen snapshot
    preprocess/        cleaning, text normalization, links, interactions, labels
    similarity/        shingles, MinHash, LSH, clusters (from scratch)
    graph/             co-activity graph, Louvain and propagation (from scratch), timing test
    features/          account features in five groups
    models/            classifiers, anomaly detectors, grouped splits, measures
    topics.py          search query to topic family
    gold.py            gold set sampling, evidence packs, agreement
    paths.py           output folders
    collection/        data collection, finished and not part of the analysis
scripts/               one script per analysis step
notebooks/             every figure, and the full reproduction run
app/                   prototype
tests/                 checks of the from-scratch algorithms and the evaluation code
```
