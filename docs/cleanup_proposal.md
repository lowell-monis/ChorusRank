# Proposal: a tidier repository and two notebooks

This proposal describes how the repository would be reorganised before the final report. Nothing here has been done yet. Nothing is deleted: anything no longer needed moves to a new `archive/` folder, where it stays in git history and can be brought back. Three questions at the end need your answer.

## 1. Two notebooks instead of nine

**Done on 13 December 2026.** The nine numbered notebooks became the two below, and the old ones moved to `archive/notebooks/` without their number prefixes.

**`notebooks/reproduce.ipynb`** is for the instructor. It opens with what the project does and how to get the data, then runs the whole pipeline one step per cell by calling the existing scripts through `chorusrank.reproduce`, so no analysis code is duplicated. It then shows the results the instructor needs to judge the project, each with a plain explanation before it:

- the data at a glance: records, accounts, and how many carry each label
- every method on the locked test set (classifiers, anomaly detectors, rules), and precision, recall and F1 at the chosen cut-off against the baselines
- the prospective test: scores frozen on 6 December against removals after that date
- the gold-set results: agreement between annotators, and how well each score finds the accounts judged coordinated

**`notebooks/report_analysis.ipynb`** holds the supporting analyses the report draws on, which the instructor does not need to rerun:

- data timing and timestamp sources
- near-duplicate search accuracy
- graph size by window, community sizes and network drawings
- the timing test
- feature groups, feature importance and time and topic hold-outs
- removal rate by coordination evidence, results by records per account, and plain against grouped splits
- label noise and calibration
- propagation variants, the pair model and the pair-filtered communities
- the error cases

Both notebooks read only the outputs the pipeline writes, and both save their figures to `figures/`. The nine old notebooks move to `archive/notebooks/`.

## 2. Figure names

The slides and any report draft refer to names such as `figures/feature_groups.png`. There are two options.

- **Keep the current names (recommended).** Nothing that already points to a figure breaks. The leading number then means "topic", not "notebook", and the notebooks say which figure belongs to which topic.
- **Rename by topic without numbers**, for example `figures/models_feature_groups.png`. A table mapping every old name to its new one would go in `docs/figure_names.md`, and the slides would need updating by hand.

## 3. Scripts

`scripts/` holds 22 files, but only 11 are analysis steps. The other eleven serve data collection or were one-off checks. One of them, `reset_dataset.py`, can wipe the database.

| Stays in `scripts/` | Moves to `scripts/collection/` | Moves to `archive/scripts/` |
|---|---|---|
| run_similarity, run_graph, run_significance, run_features, run_models, run_propagation, run_insights, run_gold, run_pair_communities, run_errors, run_prospective | run_api_collection, run_stream_collection, run_enrichment, backfill_repost_times, run_longitudinal_check (the daily workflow would be updated to the new path) | reset_dataset, inspect_current_data, pilot_test_queries, summarize_dataset, test_dedup_similarity, verify_pipeline_and_graph |

The Docker files (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) were for the collector and are not used by the analysis. They would move to `archive/docker/` unless you still use them.

## 4. Data folder

Today each stage writes to `data/processed/<stage>/<snapshot>/`, sometimes with a further run folder (for example `graph/2026-12-06/w300_all_nd-link-target/`). That spreads 80 files over 25 folders. The proposal is one folder per snapshot, one subfolder per stage in pipeline order, and fewer files per stage:

```
data/2026-12-06/
    1_snapshot/         the frozen export (unchanged)
    2_clean/            posts, accounts, labels, links, interactions, status timeline
    3_similarity/       near-duplicate pairs and clusters
    4_graph/            links and communities at the 5-minute window
    5_timing_test/      cluster and account results
    6_features/         one feature table
    7_models/<label>/   one report and one score table per label (scores, test predictions and all-account scores merged)
    8_gold/             keys, annotator packs, adjudication files, results
    9_followup/         the status checks of 10 December
data/export/2026-12-06/ the CSV copies and data dictionary for the instructor
```

Two graph variants that nothing reads any more (`w300_all` and `w300_all_nd-link`) would move to `archive/data/`. The whole data folder stays out of git, as now.

**Timing.** The annotators are still filling in the batch 2 packs inside `data/processed/gold/2026-12-06/`, so that folder must not move until they finish. The proposal is to reorganise the code, notebooks and scripts now, and to move the data folder in one step after labelling is done, together with rebuilding the data archive for the instructor.

**Parquet and CSV.** Parquet stays as the internal format, because it keeps dates and lists intact and loads fast. Everything the instructor touches is CSV: the export command writes a CSV copy of every table with a data dictionary, and the reproduce notebook shows how to open them.

## Questions

1. Figure names: keep the current numbered names, or rename them by topic with a mapping table?
2. May the nine old notebooks, the six one-off scripts and the Docker files move to `archive/`?
3. Should the data folder be reorganised as in section 4 once labelling is done, or left as it is?
