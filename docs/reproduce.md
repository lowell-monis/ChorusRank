# Reproducing the ChorusRank results

This guide explains how someone outside the team, such as the course instructor, can download the data we analysed, check that it is exactly the data our results came from, rerun every step of the analysis, and read the tables as plain spreadsheet files. Every step is a command typed in a terminal. The notebooks in `notebooks/` run the same commands and add the figures, so the two routes always give the same numbers.

## The quick route, with no data download

`notebooks/reproduce.ipynb` runs on a fresh clone with no download. It runs the real pipeline, from the near-duplicate search to the models and the published detectors, on a pseudonymised sample of 3,361 accounts stored in `sample_data/`, and then shows the results of the full run from the summaries in `results/`, which hold counts and measures but no account. In the sample every account identifier and handle is a salted hash, every word of every post is a made-up word of the same length, bios and display names are dropped, and links keep only domains that at least 20 accounts used. The salt was not kept, so the hashes cannot be reversed. Preprocessing, the gold set steps and the error analysis cannot run on the sample, because they need the raw collections, the annotators' files or profile text. The steps below rerun everything on the full data.

## Why the data is not in the repository

The analysis works on posts and profiles collected from Bluesky, a public social network, between October and December 2026. Those records contain real account names (handles) and post text. Publishing them in a public code repository would spread personal information further than the course needs, so the data folder is excluded from git. Instead the team packs the data into one zip archive and shares it privately. The repository holds only the fingerprint of that archive, so anyone who receives it can prove it has not changed.

## What you need

- Python 3.10 or newer and the `uv` package manager (installation instructions at docs.astral.sh/uv). `uv` reads `pyproject.toml` and `uv.lock` and installs the exact library versions we used, so no manual installation is needed.
- About 2 GB of free disk space for the data and the outputs.
- The link to the data archive, which the team sends separately.

Clone the repository and install the libraries:

```
git clone <repository address>
cd ChorusRank
uv sync
```

## Step 1. Download and check the data

```
uv run python -m chorusrank.archive download --url "<link from the team>"
```

The command downloads the zip archive (about 110 MB), computes its SHA-256 checksum and compares it with the value stored in `config/data_checksums.json`. A checksum is a fingerprint of a file: changing a single byte gives a completely different value, so a match proves the archive is the one our results were computed from. Only after that check does the command unpack the files, and it then checks every unpacked file against its own recorded checksum. If any check fails the command stops with a message and leaves the existing data untouched.

Some file-sharing services, OneDrive among them, show a web page before the download starts, so the link cannot be fetched by a script. In that case download the zip in a browser and unpack it with:

```
uv run python -m chorusrank.archive unpack --file "<path to the downloaded zip>"
```

which runs the same checks. At any later time, `uv run python -m chorusrank.archive verify` checks the unpacked files again.

The archive holds four kinds of files. The snapshot of 6 December 2026 (`data/snapshot/2026-12-06/`) is the frozen export of posts, profiles and daily status checks that every result is computed from. The recovered repost times (`data/processed/reposts/`) are times that the collection step looked up separately. The gold-set files (`data/processed/gold/2026-12-06/`) are the hand labels of our two annotators: the answer keys, the annotator workbooks and the adjudication files where disagreements were settled. The follow-up status checks of 10 December (`data/followup/2026-12-10/`) are used by the prospective test, which asks whether accounts we scored highly on 6 December were removed afterwards.

## Step 2. Rerun the analysis

One command reruns everything in order:

```
uv run python -m chorusrank.reproduce
```

The tool runs twenty steps. Each step reads the outputs of the earlier steps from `data/processed/` and writes its own there, then prints how many minutes it took. To see the steps and the exact commands behind each one:

```
uv run python -m chorusrank.reproduce --list
```

To run one step only, for example after changing a setting, use `--only models`. To resume from a step after an interruption, use `--from models`. The gold-set step is skipped with a message when the adjudication file is missing, and the prospective step is skipped when the follow-up files are missing, so a partial archive still produces every other result.

The whole run takes a little over an hour on a recent laptop. Most of that time goes to the two model steps (models and other_labels), because every classifier setting is tried on five validation folds for each classifier and feature combination. Each of the other steps takes a few minutes or less. The tool prints the minutes taken by each step as it finishes.

| Step | What it does |
|---|---|
| preprocess | Cleans the raw collections into tables of posts, links, interactions and accounts |
| similarity | Finds near-duplicate posts with MinHash and locality-sensitive hashing |
| graph | Builds the co-activity graph at four time windows and finds Louvain communities |
| significance | Tests whether each near-duplicate cluster posted closer in time than chance |
| features | Builds 73 features per account in five groups |
| after_label | Counts the records made after an account's first label that still reach the similarity and graph features, which the content and timing features already drop |
| models | Trains, tunes and tests the classifiers, detectors and rules on the main label |
| propagation | Spreads classifier scores over the co-activity graph |
| comparisons | Runs three published detectors (CooRnet, the Rodríguez Farrés rule, SybilHunter) on the same data |
| field_standard | Describes the groups each unsupervised route found and how many of their accounts were removed |
| clustering | Clusters accounts by their features alone with k-means, DBSCAN and agglomerative clustering, choosing every setting without labels, and compares the clusters with the labels |
| findings | Removal rates by evidence, results by records, plain against grouped splits |
| dynamic | Cuts the co-activity graph into daily slices, follows its communities from day to day, and tests the dynamic features |
| nongold | Scores coordination without hand labels, by correcting the removal classifier for unlabelled positives and by a label model over every rule |
| other_labels | Repeats the models for the three other label definitions, and for strict removal with unknown accounts left out |
| gold | Annotator agreement, pair models and evaluation against the hand labels of the settled batches, 1 and 2 by default; set `CHORUSRANK_GOLD_BATCHES=1,2,3,4,5` once later batches are settled, and a batch asked for but not settled stops the run |
| extension | Extends the gold labels to every account and trains and tests the final models on them |
| errors | Error cases and calibration of the selected classifier |
| prospective | Checks frozen scores against removals after 6 December |
| tests | Runs the unit tests |

The run is deterministic: every random step uses the fixed seed 881, set in the code, so a rerun gives the same numbers up to the last digit or two of floating-point values.

## Step 3. Look at the results in the notebooks

The notebooks read the outputs of step 2 and draw the figures. Open them with

```
uv run jupyter lab
```

and open `reproduce.ipynb` first. It runs the pipeline on the committed sample described at the top of this guide, and then shows the results of the full run from `results/`, in four tracks: removal labels as ground truth, the gold set on its own, the field-standard track, and the gold-extended labels. Both notebooks save their figures to `figures/` under names that say what they show, and explain under every figure what it shows and what to conclude from it.

| Notebook | Topic |
|---|---|
| reproduce | Runs the whole pipeline, then the labels, every method on the locked test set, decisions against baselines, later removals and the gold set |
| report_analysis | Supporting analyses: timestamps, near-duplicate search, the co-activity graph and its communities, the timing test, what drives the models, RIPPER's rules, findings, network drawings, label noise, calibration, propagation variants and the pair model |

The earlier one-topic notebooks are kept unchanged in `archive/notebooks/` for the record.

## Step 4. Read the tables as CSV files

The analysis stores its tables in Parquet, a compressed column format that keeps data types (times stay times, lists stay lists) and loads much faster than plain text. For reading the data in a spreadsheet or another language, one command writes a CSV copy of every analysis table:

```
uv run python -m chorusrank.archive export-csv
```

The copies go to `data/export/2026-12-06/`, together with `data_dictionary.md`, which describes every table and every column in plain words. Lists and nested values are written as JSON text, and times as ISO 8601 text (for example `2026-10-29T14:05:00+00:00`). The export folder is excluded from git because it holds the same handles as the data.

## For the team: rebuilding the archive

If any file in the archive changes, for example when the second batch of the gold set is adjudicated, rebuild the archive and its checksums with

```
uv run python -m chorusrank.archive pack
```

then upload the new `dist/chorusrank_data_2026-12-06.zip` to the same private location and commit the updated `config/data_checksums.json`. An old archive will no longer match the new checksums, which is the intended behaviour.
