# ChorusRank submission checklist

This document lists everything that is left before the final report and code are submitted for CSE 881, stage by
stage. It was written on 10 December 2026 after reading the project plan, the proposal and the whole repository,
running every test, and rerunning the full pipeline on the frozen snapshot of 6 December 2026.

The document has five parts.

- **Part A** goes through each stage of the project in the order the data flows. For each stage it says what the
  stage does, what state it is in, and what is still left to do, with the reason each item matters and what
  "done" looks like.
- **Part B** collects ideas to improve each stage beyond the minimum. Each idea names the standard method,
  what it assumes, and how it would be evaluated.
- **Part C** describes prototype ideas, including your idea of pasting a link to a post.
- **Part D** explains why the project stores its data as Parquet files and proposes a readable export.
- **Part E** maps every objective in the proposal to where it is answered.

Each to-do item in Part A is marked with its priority.

- **Must do**: without it the submission is incomplete or a result is wrong.
- **Should do**: a careful grader would notice its absence.
- **Optional**: improves the work but can be stated as future work.

---

## A few terms used throughout

**Account labels.** The project needs to know which accounts are "bad" in order to train and test models. No one
gives us that directly, so it is built from what Bluesky itself did to each account, recorded by checking every
account once a day. Four versions are built, each a column with 1 (bad), 0 (normal) or blank (unknown):

- `y_strict` ("strict removal"): 1 when Bluesky took the account down or suspended it at any point. This is the
  main label used everywhere unless stated otherwise. 241 of 32,187 accounts are positive.
- `y_sustained` ("removal that stayed"): 1 when the account was taken down and was still down at its last check.
  A takedown that Bluesky later reversed may have been a mistake, so this is a cleaner but smaller label
  (121 positives).
- `y_coord` ("removal or moderation label"): 1 for a strict removal or a Bluesky moderation label such as spam,
  impersonation or inauthentic (291 positives).
- `y_broad` ("any disappearance"): 1 for any of the above or when the account was deactivated and never came back
  (457 positives).

An account is 0 only when it was checked successfully at least 3 times over at least 2 days, was always active,
and never had a negative moderation label. Everything else is unknown (404 accounts for the strict label).

**Positive-unlabelled setting.** Accounts Bluesky did not remove are not proven normal; some are bad accounts
Bluesky missed. A problem where only the positives are confirmed is called positive-unlabelled learning (Elkan
and Noto, 2008). The practical consequence is that every precision we report is a lower bound.

**Campaign group.** Accounts that posted near-copies of each other's text, or that are linked in the co-activity
graph, are put in the same campaign group. A group always goes entirely to training or entirely to testing, so a
model never sees one member of a campaign while being tested on another. This is called a grouped split.

**Locked test set.** About 20% of the accounts (6,631 accounts, 38 strict positives) were set aside once, by
campaign group, before any model was trained. Every model choice is made on the other 80%. The test set is used
only for the final measurement.

**Average precision.** The main score for ranking accounts. Sort all test accounts from most to least suspicious.
Walk down the list, and each time you reach a truly removed account, note the share of removed accounts among
everything above it (the precision at that point). Average precision is the mean of those values. It is 1 for a
perfect ranking. For a random ranking it equals the share of positives, about 0.006 on the test set, so a model
must be compared with that number, not with 0 or 0.5. It is used instead of accuracy because when fewer than one
account in a hundred is positive, a model that calls everyone normal is already 99% accurate.

**Receiver operating characteristic area under the curve.** The probability that a randomly chosen removed account
gets a higher score than a randomly chosen normal one. 0.5 means a coin flip and 1 means perfect. It is reported
next to average precision because it does not depend on how rare positives are, which makes it easier to compare
across label versions, but it can look good even when the top of the list is mostly wrong.

**Precision at k and lift.** Precision at 50 is the share of truly removed accounts among the 50 accounts the
model ranks highest, the list a moderator would actually read. Lift is that precision divided by the positive
share, so a lift of 20 means the top of the list is 20 times richer in removed accounts than a random list.

**Feature groups.** Account features come in five groups, named by a letter in the code: profile (p, such as
follower counts and account age), content (c, such as links and hashtags per post), timing (t, such as gaps
between posts), similarity (s, how much of the account's text is copied with other accounts) and graph (g, its
position in the co-activity graph). In the result files, a model name such as `forest_pctsg` means a random
forest trained on all five groups, and `forest_p` the same model on profile features only.

**Propagation variants.** ChorusRank propagation starts from each account's classifier score and repeatedly
mixes in the scores of the accounts it is linked to. The variants differ in how links are weighted, and are named
V0 to V7 in the result files: V0 is the classifier alone with no propagation; V1 uses only the graph, starting from
known removals in the training set; V2 is SybilHunter as published, without the "restart" term that keeps each
account close to its own score; V3 counts every strong link equally; V4 weights links by the co-activity weight
and keeps all links; V5 uses the co-activity weight on strong links only; V6 weights strong links by the pair
model trained on removals; V7 weights them by the pair model trained on hand-labelled clusters.

---

## Part A. What is left, stage by stage

### A1. Data collection and the snapshot

**What it does.** The collector searched Bluesky's public search for 36 crypto, giveaway and wallet-recovery
queries, stored 74,467 posts and reposts from 32,187 accounts in MongoDB, fetched each account's profile, and has
checked every account's status once a day since 30 October with a GitHub workflow. On 6 December 2026 the three
database collections were frozen into Parquet files in `data/snapshot/2026-12-06/` with a manifest of row counts
and export time. Every analysis step reads only this snapshot, so results do not change as the database grows.

**State.** Done and reproducible. The snapshot can also be rebuilt from the database with the `--before` cutoff,
and this was checked to give identical labels.

**Left to do.**

1. *Must do.* **Host the data archive and give the instructor the link.** The tooling is built:
   `uv run python -m chorusrank.archive pack` writes `dist/chorusrank_data_2026-12-06.zip` (14 files, 110 MB: the
   snapshot, the recovered repost times, the gold-set keys, packs and adjudication files, and the follow-up status
   checks used by the prospective test) and records its SHA-256 checksum, a fingerprint that changes if any byte
   changes, in `config/data_checksums.json`. `uv run python -m chorusrank.archive download --url <link>` fetches,
   checks and unpacks it, and `unpack --file <zip>` does the same for a zip downloaded by hand. Pack, verify and
   unpack into an empty folder were tested, and a corrupted file is refused. What is left is your decision on where
   to host it. The archive holds real handles, so it should not be public: the two private options are an MSU
   OneDrive link shared only with the instructor, or a Zenodo record with restricted access that the instructor
   requests. OneDrive links usually open a web page first, so the instructor would download by hand and use
   `unpack --file`. Done when the zip is uploaded, the link is sent to the instructor, and the archive is rebuilt
   and re-uploaded if the gold batch 2 adjudication is added (the checksums change then).
2. *Must do.* **State in the report that the analysed posts came from the search interface, not the Jetstream
   stream.** The proposal promised a Jetstream stream of posts, follows, reposts and likes. The stream collector
   exists in `src/chorusrank/collection/` but its data is not part of the snapshot. The search interface returns
   the newest posts first, which is why 31,500 of the 74,467 posts fall in the last 9 days before collection
   (22 to 30 October). This affects every time-based result and must be stated as a limitation.
3. *Should do.* **Turn off the daily status check after grading.** `.github/workflows/daily_recheck.yml` still
   runs every day. It is useful until the report, because each day adds accounts to the prospective test (A12).
   Done when it is disabled after grades and the end date is noted in the README.

### A2. Preprocessing

**What it does.** `src/chorusrank/preprocess/` turns the three raw collections into clean tables: one row per post
with a corrected time, normalised text for comparison, links in one standard form, every reply, quote, repost and
mention as an interaction between two accounts, each account's daily status history, and the labels. Its README
explains every step and `data/processed/pp/2026-12-06/report.md` gives before-and-after counts.

**State.** Done. 286 post times were replaced by the server's time because the posting app's time was more than
5 minutes ahead or more than a day behind, 188 repost times were recovered, and 2,491 deleted posts keep their
text.

**Left to do.**

1. *Should do.* **Put the data-quality table in the report.** The proposal's preprocessing point depends on
   showing the wrangling. Done when the report has one table of each step with its before and after counts, taken
   from `report.md`.
2. *Should do.* **Explain the 96 accounts that have no usable post time.** The timing test reports 32,091 accounts
   while the label table has 32,187. The 96 missing accounts have no post with a time. Done when the report
   footnotes the difference.
3. *Optional.* **Add unit tests for link canonicalisation and timestamp correction.** Only text normalisation has
   a test. These two steps change many rows, so a test protects them against later edits.

### A3. Near-duplicate search (MinHash and locality-sensitive hashing)

**What it does.** Two posts are near-duplicates when they share most of their five-character pieces of text. The
share is measured by the Jaccard similarity, the number of shared pieces divided by the number of distinct pieces
in either post. Comparing all 2.1 billion pairs of posts is too slow, so the project uses two standard techniques
written from scratch. MinHash compresses each post into 128 numbers such that two posts agree on a given number
with probability equal to their Jaccard similarity. Locality-sensitive hashing then cuts those 128 numbers into 32
bands of 4 and only compares posts that agree on a whole band, which happens mostly for similar posts. Every
candidate pair is then checked with the exact Jaccard similarity, and pairs of at least 0.6 are kept and joined
into clusters.

**State.** Done and validated. On a sample, 32 bands of 4 rows found every true pair (recall 1.0) while comparing
only 0.014% of all pairs, and the MinHash estimates match the `datasketch` library within the error the theory
predicts. Near-duplicate search finds 54% more copied posts than exact matching (17,041 against 11,084).

**Left to do.**

1. *Should do.* **Explain the band choice in the report.** The plan suggested 16 bands of 8 rows. The project uses
   32 of 4, whose comparison curve rises around a similarity of 0.42, well below the 0.6 cut, so almost every true
   pair becomes a candidate and the exact check removes the false ones. The band-layout figure in the former similarity notebook shows
   16 of 8 would miss 17% of true pairs. Done when the report gives this reason.
2. *Optional.* **Report the share of clusters that chain together unrelated texts.** Joining pairs into clusters
   can link text A to C through B even when A and C are not similar. The plan asked for this check. Done when the
   report gives the share of pairs inside clusters whose similarity is below 0.6.

### A4. Co-activity graph and Louvain communities

**What it does.** Each account is a node. Two accounts are linked when they posted the same near-duplicate text,
the same link, or replied to or mentioned the same account within 5 minutes of each other. Each link is weighted by
how many times this happened, with shared links and targets weighted by how rare they are (inverse document
frequency, a weight that is high for an item few accounts share and near zero for one everybody shares). Louvain,
written from scratch, then splits the graph into communities: groups of accounts with many links inside and few
links outside, measured by modularity (the share of link weight inside communities minus what random wiring would
give).

**State.** Done and validated. 1,435 accounts, 2,430 links, 411 communities. The from-scratch Louvain reaches the
same modularity as the `python-louvain` library (0.904) and the same partition (normalised mutual information of
1.0, where 1 means identical groupings).

**Left to do.**

1. *Should do.* **State the known weakness of Louvain.** Louvain can produce communities that are internally
   disconnected. Leiden (Traag et al., 2019) fixes this. Done when the report mentions it in one sentence.
2. *Optional.* **Decide on the time-sliced graph.** See `docs/dynamic_graph_proposal.md`, which waits for your
   decision.

### A5. Timing permutation test

**What it does.** For each near-duplicate cluster it asks: did these accounts post closer together in time than
chance would produce? The observed value is the median time gap between posts of different accounts in the
cluster. Chance is simulated by shuffling post times among all posts of the same topic family and day, 1,000
times, which keeps daily rhythms but breaks any coordination. The p-value is the share of shuffles with a median
gap at least as small as the observed one. Because 1,152 clusters are tested, some would pass by luck, so the
Benjamini-Hochberg correction turns p-values into q-values that control the expected share of false discoveries.

**State.** Done. 584 of 1,152 clusters pass at a q-value below 0.05, with a typical gap of 59 seconds. The test is
also run on Louvain communities, but those are built from accounts acting within 5 minutes, so they are bound to
pass. Only the near-duplicate cluster result is evidence.

**Left to do.**

1. *Must do.* **Report the gold-set result next to the timing test.** In the hand-labelled clusters, 2 of 15
   clusters that passed the timing test were judged coordinated against 6 of 15 that failed. With 15 clusters per
   group this is not a reliable difference, but it means passing the timing test does not by itself show
   coordination. News headlines shared by many people in the same minutes pass the test too. Done when the report
   says this.
2. *Should do.* **Describe the test's assumption.** Shuffling within topic and day assumes posts of one topic on
   one day are interchangeable apart from coordination. A breaking news story violates this, because everyone posts
   about it in the same hour. Done when the report names this as the main source of false positives.

### A6. Labels

**What it does.** Builds the four label versions described in the terms section from the daily status history
and the moderation labels.

**State.** Done after the label fix of 8 December, with tests for every rule in `tests/test_labels.py`.

**Left to do.**

1. *Must do.* **State the label limits in the report.** Removal by Bluesky measures spam and abuse more than
   coordination: only 23 of the 241 removed accounts share a near-duplicate post with another account. 120 of the
   241 removed accounts were active again later. Done when the report says removal is a noisy stand-in for
   coordination, names the positive-unlabelled setting, and gives both the main run and the run that drops unknown
   accounts.
2. *Should do.* **Close the last loose label rule or state it.** The collector's "suspended label" status still
   matches label names loosely and counts toward the strict label (preprocessing README, "Known label issues").
   Done when it is fixed with your approval, or stated as a limitation.

### A7. Gold set (hand-labelled sample)

**What it does.** Because removals are a poor stand-in for coordination, two annotators labelled a sample by hand:
30 near-duplicate clusters (coordinated or not) and 120 accounts (part of coordinated inauthentic activity or
not), drawn from strata so that rare kinds still appear. Each item keeps its inclusion probability, the chance it
was drawn, so results can be weighted back to the whole population by counting each item as 1 divided by that
probability (Horvitz-Thompson weighting). Agreement is measured with Cohen's kappa, the agreement beyond what
chance would give: 0 is chance level and 1 is full agreement.

**State.** Labelled and settled, at half the planned size (30 of 60 clusters, 120 of 240 accounts). Kappa is 0.34
for clusters (95% interval 0.13 to 0.56) and 0.25 for accounts (0.06 to 0.45), "fair" agreement on the Landis and
Koch scale. 8 clusters and 9 accounts were settled as coordinated.

**Left to do.**

1. *Must do.* **Check whether the account annotators were blinded.** 8 of the 9 accounts settled as coordinated
   came from the "removed by Bluesky" pool, and none of the 33 accounts drawn from the co-activity graph was judged
   coordinated. The `opened_live_profile` column is empty in both packs, so we cannot tell whether the annotators
   saw on the live page that an account had been removed. If they did, the gold labels partly copy Bluesky's
   labels and cannot test them independently. Done when both annotators confirm how often they opened live
   profiles and the report states it.
2. *Must do.* **Report the gold set at its actual size with its limits.** Done when the report gives the size, both
   kappas with intervals, the time spent, and says conclusions from 9 coordinated accounts are tentative.
3. *Should do.* **Label the second batch.** Batch 2 is drawn: clusters C031 to C060 and accounts A121 to A240, in
   `annotator_1_batch2.xlsx`, `annotator_2_batch2.xlsx` and `key_batch2.csv`. The `score`, `pairs` and `evaluate`
   steps of `scripts/run_gold.py` now read every batch. `score` reports kappa for each batch and for all batches
   together, and writes `adjudication_batch2.xlsx` for settling disagreements once both packs are filled in. The
   chance that an item was drawn is recomputed over both batches (items drawn from a stratum in all batches,
   divided by the stratum's size), so the weighting stays correct. Results use only batches whose adjudication file
   exists, so nothing changes until batch 2 is settled. This was tested on a copy of the outputs with simulated
   batch 2 labels, and batch 1 results came out unchanged. Done when both annotators fill in their batch 2 packs,
   disagreements are settled in `adjudication_batch2.xlsx`, the gold step is rerun, and the data archive is rebuilt
   (A1).
4. *Should do.* **Make the rubric's evaluation command match the reproduce notebook.** Step 8 of
   `config/labeling_rubric.md` says to evaluate against the run that drops unknown accounts, but the reproduce
   notebook evaluates against the main run. Done when both say the same.

### A8. Features

**What it does.** Builds 73 columns per account in the five groups described above. Profile, content and timing
features only use posts made before the account's first removal evidence, so they cannot see the outcome.

**State.** Done. Rebuilding the table gives an identical result (checked again on 10 December).

**Left to do.**

1. *Should do.* **Apply the "before first removal" rule to similarity and graph features too.** These two groups
   use all posts, including any posted after removal. The effect is probably small, since removed accounts rarely
   post afterwards, but it is an inconsistency a grader could find. Done when the rule is applied (it changes the
   method, so it needs your approval) or the report states it.
2. *Optional.* **Add unit tests for the profile and content features.** Only timing helpers have tests.

### A9. Classifiers and baselines

**What it does.** Trains three standard classifiers on the accounts: logistic regression (a weighted sum of
features passed through an S-shaped curve), random forest (many decision trees on random subsets, averaged) and
gradient boosting (small trees added one at a time, each correcting the last). Removed accounts are weighted up so
the rare class counts. Baselines: the same models on profile features only, four anomaly detectors that never see
labels (isolation forest and others), and two simple rules (the 20-minute rule and "shares a near-duplicate").

**State.** Done. The model chosen on the validation folds is the random forest on all features: average precision
0.068 on the locked test set (95% interval 0.021 to 0.142) against 0.006 for a random ranking, receiver operating
characteristic area 0.74, precision at 50 of 0.14. Adding similarity and graph features does not improve on
profile, content and timing together (0.069).

**Left to do.**

1. *Must do.* **Use the corrected time and topic hold-out results.** (Fixed in this round, see A10.)
2. *Should do.* **Report the validation choice, not the best test score.** Gradient boosting scored higher on the
   test set (0.081) but was not chosen on validation. Picking it after seeing test results would use the test set
   to make a choice. Done when the report gives the chosen model's result and mentions the other in one sentence.
3. *Should do.* **Explain why the 20-minute rule scores zero on the test set.** It flags 60 accounts, 9 removed,
   but all 9 belong to campaign groups that the split put in training, so its 10 test accounts include no removed
   one. Done when the report says this, so the zero is not read as "the rule fails".

### A10. The grouped train, validation and test split

**What it does.** Sets aside the locked test set by campaign group, chooses settings by five-fold grouped
cross-validation inside the training accounts (train on four fifths, validate on the fifth, rotate), refits the
chosen model on all training accounts, and scores the test set once.

**State.** Correct for the main experiment: no campaign group is in both training and test. The findings step
shows that a plain split, which ignores groups, overstates average precision (0.094 against 0.071).

**Bug found and fixed in this round.** The "leave one slice out" experiment trains on two time periods (or topic
families) and tests on the third. It did not apply the group rule: 93 campaign groups with 1,321 accounts and 9
removed accounts had members in more than one time period, so the same campaign sat in training and test. The fix
in `src/chorusrank/models/splits.py` leaves out of training any account whose campaign group has a member in the
tested period, with a new test in `tests/test_models.py`. The models were rerun.

**Left to do.**

1. *Must do.* **Use the new slice table.** The rerun changed the earliest period most: T1 average precision fell
   from 0.0069 to 0.0054 and its ROC AUC from 0.65 to 0.60. The other slices moved by less than 0.006 in average
   precision (T2 0.031 to 0.026, T3 0.049 to 0.050, F1 0.014 to 0.014, F2 0.025 to 0.025, F3 0.037 to 0.037), and
   every slice is still better than random. Training now uses about 18,600 to 22,100 accounts per slice. The main
   results did not change: the features came out identical and the selected model is still the random forest. Done
   when the report's time and topic table comes from the rerun `report.json`, as the former models notebook now does.

### A11. ChorusRank propagation and the pair model

**What it does.** ChorusRank is the project's own algorithm, adapted from SybilHunter (Mao et al., 2022). Each
account starts from its classifier score. Repeatedly, each score is replaced by a mix: a share alpha of the average
score of its linked accounts and the rest its own starting score (the "restart"). This converges to a known closed
form, the same as label propagation in lecture 12. Links can be filtered to "strong links" (the two accounts share
a neighbour or acted together at least twice) and weighted by a pair model, a classifier that predicts from the
link's evidence whether the two accounts belong together.

**State.** Built and tested against the closed form, but not shown to help. Only 2 of the 38 test positives are in
the co-activity graph, so the locked test set cannot judge propagation. On the 1,435 graph accounts, average
precision rises from 0.110 (classifier alone) to 0.17 to 0.23 depending on the variant, but with only 20 removed
accounts in the graph these numbers move a lot with small changes. On the gold set and the prospective test all
variants are within 0.01 of the classifier alone.

**Left to do.**

1. *Must do.* **Present propagation as built, tested and not shown to help, with the reason.** Done when the report
   says so in plain words and does not claim a gain.
2. *Should do.* **Note one small overlap.** One gold account is a member of a labelled cluster that trained the
   hand-label pair model, so V7 was evaluated on one account it partly saw. Done when the report mentions it, or
   that account is left out of the V7 evaluation.

### A12. Prospective test

**What it does.** The scores frozen on 6 December are checked against accounts Bluesky removed after that date,
using a later export of the database. This is a test on the future that no model could have seen.

**State.** Done with the 10 December export: 32 accounts removed after the snapshot. The classifier ranks them well
overall (receiver operating characteristic area 0.81) but the top of the list is thin (one of them in the top 50,
average precision 0.006 against 0.001 for random). The isolation forest and the 20-minute rule are at chance.
Identical precision-at-k values across methods are a coincidence of small numbers: each method has exactly one
later-removed account in its top 50, a different one each time.

**Left to do.**

1. *Should do.* **Rerun just before submission.** Each extra day of status checks adds later removals and makes the
   test stronger. Done when `run_prospective.py` is run with a fresh export and the report uses that date.

### A13. Error analysis and calibration

**What it does.** Lists the 10 highest-scored test accounts Bluesky did not remove and the 10 lowest-scored ones it
did, for reading by hand, and checks calibration: whether a score of 0.3 means about 30% of such accounts are
removed. The Brier score is the mean squared difference between score and outcome; lower is better.

**State.** The cases are written to `error_cases.csv`. The Brier score is 0.0099, worse than predicting the base
rate for everyone (0.0057). This is expected: positives were weighted up in training, so scores run high.

**Left to do.**

1. *Must do.* **Code the error cases by reason.** The plan asked for each false positive and false negative to be
   labelled with a reason (news bot, single-post scammer, removed for non-spam reasons, and so on). Done when a
   table of reasons is in the report.
2. *Should do.* **Call the score a ranking, not a probability.** Done when the report and the prototype say so, or
   a calibration step is added (Part B).

### A14. Figures and notebooks

**What it does.** Two notebooks make every figure and save it to `figures/` under descriptive names. `notebooks/reproduce.ipynb` reruns the whole
pipeline and shows the key results, and `notebooks/report_analysis.ipynb` holds the supporting analyses. On 13 December the nine
numbered notebooks were merged into these two and moved to `archive/notebooks/` without their number prefixes. The history below
names them by those archived names.

**State.** All run without errors or warnings. In this round each notebook was rewritten as an analysis report:
it opens with its purpose and defines its terms, and under each figure says what the figure shows and what to
conclude. Numbers in the text were checked against the outputs of the 10 December rerun. The former reproduce notebook now runs
the same step list as the command-line tool (A17). Specific fixes: the former models notebook no longer prints handles and
explains why the forest was selected although boosting scores higher on the test set; the former models notebook had said no
removed test account is in the graph, but two are; the former findings notebook said "three findings" but had four, and used an
outdated plotting option; the former network notebook had a hand-typed community number, now chosen by a stated rule; the former final_results notebook
had a hand-typed group size and now explains why the scores are not probabilities and why every method has the
same precision at 50 in the prospective test.

**Left to do.**

1. *Must do.* **Remove real handles from the committed the former models notebook.** The error-analysis tables printed about 20
   real Bluesky handles, and that output is committed and pushed. This breaks the project's rule that real handles
   stay out of git. The rerun notebook no longer prints handles. Done when you decide whether to rewrite the git
   history (which needs a force push) or keep the repository private until grading ends.
2. *Must do.* **Keep the notebook text in step with the numbers.** The conclusions under each figure quote numbers
   from the 10 December run. If any step is rerun with different results (for example after gold batch 2), the
   quoted numbers in the two notebooks must be checked again. Done when the final run's outputs and the text agree.

### A15. README and documentation

**State.** The README explains setup, data access, every step and the tests. The preprocessing README is thorough.

**Left to do.**

1. *Should do.* **Bring the README up to date and add a "Reproduce our results" section.** It lists only six of the old notebooks, this checklist, the dynamic graph proposal or the new
   reproduction commands. `docs/reproduce.md` now holds the full instructions (download, check, rerun, notebooks,
   CSV export, run times), so the README section can be short and point to it. Done when the README matches the
   repository. (Needs your approval.)
2. *Should do.* **Move the dangerous old scripts.** `scripts/reset_dataset.py`, `scripts/test_dedup_similarity.py`
   and `scripts/verify_pipeline_and_graph.py` sit beside the analysis scripts; the first can wipe the database. The
   plan asked for them to be moved to `scripts/legacy/` with a warning. (Needs your approval, since it moves files.)
3. *Done.* **Explain the data format and add a readable export.** See Part D.

### A16. Tests

**State.** 70 tests pass. They check MinHash against the `datasketch` library, locality-sensitive hashing against
brute force, Louvain against `networkx` and `python-louvain`, propagation against its closed form, the timing test,
the labels, the splits and the gold-set weighting.

**Left to do.**

1. *Optional.* **Add tests for the scripts' glue code.** The findings, error, prospective and pair-community
   scripts have no tests. The slice leakage bug lived in exactly this kind of code.

### A17. Reproducibility

**State.** One command reruns everything: `uv run python -m chorusrank.reproduce` runs fourteen steps in order,
from preprocessing to the tests, and prints the minutes each takes. `--list` shows the exact commands behind each
step, `--only <step>` runs one step, and `--from <step>` resumes. The former reproduce notebook calls the same step list one cell
per step, so the notebook and the command line cannot drift apart. `docs/reproduce.md` explains the whole path for
the instructor: install with `uv sync`, download and check the data, rerun, open the notebooks, and export CSV
copies. The former reproduce notebook reran every step on 10 December without errors, the feature table came out identical to the
previous run, and the main results matched to the last digit or two.

**Left to do.**

1. *Must do.* **Record the final run.** Done when the report appendix gives the snapshot date, the git commit of
   the final run, the command `uv run python -m chorusrank.reproduce`, and its run time (a little over an hour).

### A18. The final report

**Left to do.**

1. *Must do.* **Write the report.** Done when it covers every objective in Part E, uses the figures in `figures/`,
   states every limitation above, and has the appendix (README, reproduce notebook, snapshot link, test command).

### A19. Submission logistics

1. *Must do.* **Give the instructor access** to the repository (public, or added as a collaborator) and to the
   snapshot archive.
2. *Must do.* **Prototype URL or screenshots.** See Part C.

---

## Part B. Ideas to perfect each stage

Each idea names the standard method, its assumptions, and how it would be judged.

**Collection.** *General-traffic baseline.* Run the stream collector for 24 hours without keyword filtering and
measure how often near-duplicate clusters occur there. Assumption: one day of unfiltered traffic is
representative. Judged by the ratio of near-duplicate rates, keyword-selected against general. It would let the
report say how unusual the found clusters are.

**Preprocessing.** *Look-alike character folding.* Map characters that look alike across alphabets (a Cyrillic "а"
for a Latin "a") to one form, following Unicode Technical Standard 39. Assumption: scammers use look-alike
characters to dodge exact matching. Judged by how many extra near-duplicate pairs it creates and a hand check of a
sample.

**Near-duplicate search.** *Word-level shingles as an ablation.* Repeat the search with three-word pieces instead
of five-character pieces. Judged by recall against brute force on the same sample and by how many clusters change.
*Chaining check*, see A3.

**Co-activity graph.** *Backbone filtering.* The disparity filter (Serrano, Boguñá and Vespignani, 2009) is already
written; report how communities change when weak links are removed. Assumption: a link's weight is meaningful
relative to each account's total. Judged by modularity and by how the gold clusters fall into communities.
*Leiden communities* (Traag et al., 2019), judged by modularity and by whether every community is connected.
*Time-sliced graph*, see `docs/dynamic_graph_proposal.md`.

**Timing test.** *A null model that keeps bursts.* Shuffle times within topic and hour instead of topic and day.
Assumption: posts within an hour are interchangeable. Judged by whether clusters labelled not coordinated (news
headlines) stop passing.

**Labels.** *Positive-unlabelled correction.* Elkan and Noto (2008) show that a classifier trained on positive
against unlabelled scores, divided by the share of positives that were labelled, estimates the true probability.
That share can be estimated from the gold set. Assumption: Bluesky's removals are a random sample of all bad
accounts, which is doubtful. Judged by whether the estimated number of missed bad accounts agrees with the gold
set's estimate.

**Gold set.** *Second batch, a third adjudicator, and calibration rounds.* Assumption: annotators apply the rubric
the same way. Judged by kappa before and after a calibration discussion on 10 items. Kappa below 0.4 suggests the
rubric needs sharper examples.

**Features.** *Mutual information ranking.* Rank features by how much knowing them reduces uncertainty about the
label. Judged by whether the top features agree with permutation importance.

**Classifiers.** *Nested cross-validation for the slice experiments*, so settings for each held-out period are
chosen without it. Judged by the spread of results across periods. *Precision and recall with intervals*
(bootstrap over campaign groups) at the chosen threshold.

**Propagation.** *A larger graph.* Build the co-activity graph at the 1-hour window (2,825 accounts) so more
positives sit in the graph. Assumption: links within an hour still mean coordination. Judged by average precision
on graph accounts and by the gold set.

**Prospective test.** *Rerun weekly until submission* and report the trend with each date's count.

**Calibration.** *Platt scaling or isotonic regression.* Fit a one-feature logistic regression (Platt) or a
step function (isotonic) that maps scores to removal rates, on the validation folds only. Judged by the Brier score
and the calibration curve on the test set. Needed before any page shows a "probability".

**Reproducibility.** *Continuous testing.* A GitHub workflow that runs `uv run pytest -q` on each push. Judged by a
green badge.

---

## Part C. Prototype ideas

The proposal promised a web application where a user enters an account and sees its coordination risk score,
similar accounts and a neighbourhood graph, using live data. One fact limits every idea below: the scores are
rankings trained on Bluesky removals in crypto and giveaway conversations, not calibrated probabilities of
coordination. A page may say "this account ranks in the top 1% of accounts in our sample" but not "there is an 82%
chance this account is coordinated", unless the calibration step in Part B is done first, and even then only for
accounts like those in the sample.

### C1. Post link lookup (your idea)

**What it does.** Paste the link of a Bluesky post. The page fetches the post through the public interface, cleans
its text with the same preprocessing code, computes its MinHash numbers, and looks up near-duplicates in the
snapshot's locality-sensitive hashing index. It shows the matching posts, the accounts that posted them, how far
apart in time, and whether those accounts form a Louvain community or passed the timing test. It also scores the
post's author with the account model.

**Needs.** The saved MinHash numbers (`signatures.npy`) and a saved band index, the preprocessing functions, the
saved classifier, and the public post and profile endpoints. About one to two days.

**Honest claim.** "This post matches N posts by M other accounts in our collection, posted within T minutes of each
other; those accounts form a group that posted in tighter sync than chance." That is a fact. A "probability of
coordination" for a single post cannot be claimed, because there are no labels for posts, only for accounts, and a
post model would learn "sounds like a crypto scam". A post outside our topics will usually match nothing, and the
page must say "no matches in our collection" rather than "not coordinated".

### C2. Account lookup with explanation

**What it does.** Enter a handle. Shows the account's score as a percentile, the five features that pushed it up
most (permutation-based or tree-based contributions), its near-copies, its linked accounts, and a drawing of its
neighbourhood in the co-activity graph. This is closest to the proposal and partly exists in
`app/streamlit_app.py`. Adding live lookup means fetching the last 50 to 100 posts of any account, building its
features with the same code, and scoring it, with a warning when the account looks nothing like the training data.

**Needs.** What the app already loads, plus a graph drawing (`networkx` and a plotting library) and the live fetch.
About one day for the offline version, one more for live.

**Honest claim.** A ranking relative to accounts in crypto, giveaway and wallet-recovery conversations, with the
evidence that produced it.

### C3. Community explorer

**What it does.** A table of Louvain communities and near-duplicate clusters with size, timing test result, topic
family, and share removed by Bluesky. Selecting one shows its graph, its posts in time order, and the template
text with the differences between copies highlighted.

**Needs.** Existing outputs only. About one day.

**Honest claim.** Every number is a measured fact, so this is the safest page.

### C4. Campaign timeline

**What it does.** For one community, a strip chart with time across and one row per account, a mark for each post,
coloured by template. Coordinated bursts show as vertical stripes.

**Needs.** Posts, clusters and communities. Half a day.

**Honest claim.** Shows timing directly. Good for slides.

### C5. Moderator review queue

**What it does.** A ranked list of the highest-scoring accounts not yet removed, each with its evidence and buttons
to mark "coordinated", "not coordinated" or "unsure". The marks are saved and become new gold labels.

**Needs.** Scores, evidence, and a place to store marks. One to two days.

**Honest claim.** Directly measures precision at k as people review. It also grows the gold set, which would
address its small size.

### C6. Live pulse (plan stretch goal)

**What it does.** Reads the live Jetstream stream and, every 10 minutes, lists texts or links posted by at least 3
different accounts within 20 minutes, using the Misra-Gries frequent-items summary (a fixed number of counters
that is guaranteed to keep every item above a known frequency). Needs no labels.

**Needs.** The stream collector, the MinHash band keys, a counter summary. Two days, and the demo depends on
network access.

**Honest claim.** "These items are being posted by many accounts at once right now", nothing more.

**Recommendation.** C2 plus C3 cover the proposal's promise with the least risk; C1 is the most memorable demo and
reuses most of C2. Host on Streamlit Community Cloud with a small bundle of scores, clusters and posts of scored
accounts, with handles shown only where they are public, or show screenshots in the report.

---

## Part D. Why Parquet files and not one long CSV

The data is stored as several Parquet files rather than one CSV for three reasons.

**One table per kind of thing.** Posts, accounts, links, interactions, clusters and communities are different
things with different numbers of rows: one account has many posts, one post has many links. Putting them in one
long table would repeat every account's profile on every one of its posts and would need empty columns wherever a
row has no link. Keeping one table per kind of thing, joined by keys such as the account identifier, is the
standard way to store related data (database normalisation).

**Types are kept.** Parquet stores each column with its type. Timestamps stay timestamps with their time zone,
lists (such as the emoji in a post) stay lists, and numbers stay numbers. A CSV stores everything as text, so every
reader would have to re-parse dates, and lists would need a home-made encoding.

**Smaller and faster.** Parquet compresses each column separately and lets a program read only the columns it
needs. The posts table is 50 MB as Parquet and would be several times larger as CSV.

**Readable copies (done).** `uv run python -m chorusrank.archive export-csv` writes CSV copies of 16 analysis
tables to `data/export/<snapshot>/`, from posts and accounts to features and final account scores, together with
`data_dictionary.md`, which describes every one of the 304 columns in plain words. The descriptions live in
`config/data_dictionary.yaml`, and the export prints a warning for any column without a description. Lists
and nested values are written as JSON text and times as ISO 8601 text. The copies contain real handles, so
`data/export/` is excluded from git, like the rest of `data/` and the archive folder `dist/`.

---

## Part E. Proposal objectives and where they are answered

| proposal objective | where it is answered | status |
|---|---|---|
| 1. Data collection: stream of posts, follows, reposts and likes; profile enrichment; labeler tags; daily status check | `src/chorusrank/collection/`, daily workflow, `snapshot.py` | Done, but the analysed posts came from the search interface, not the stream (A1) |
| 2. Preprocessing: deduplication, text normalisation, timestamps, deleted content, sparse labels, integration | `src/chorusrank/preprocess/` and its README, the former data notebook | Done |
| 3. Algorithms from scratch: MinHash, locality-sensitive hashing, co-activity graph, Louvain | `similarity/`, `graph/coactivity.py`, `graph/louvain.py`, tests against libraries, the former similarity and graph notebooks (now in the two notebooks) | Done |
| 3b. Own algorithm (from the plan): ChorusRank propagation and pair model | `graph/propagation.py`, `graph/pairs.py`, the former final_results notebook | Built and tested, no measurable gain (A11) |
| 4. Ground truth from moderation labels and takedowns | `preprocess/labels.py` | Done |
| 4b. Hand-labelled gold set (from the plan) | `gold.py`, `scripts/run_gold.py`, rubric | Half size, fair agreement, blinding to verify (A7) |
| 5. Classifiers against profile-only and isolation forest baselines | `scripts/run_models.py`, the former models and final_results notebooks (now in the two notebooks) | Done |
| 5b. At least three time or topic slices | leave-one-slice-out in `run_models.py` | Done, rerun with the leakage fix (A10) |
| 5c. Precision, recall and F1 (the balance of the two) | `report.json`, the former final_results notebook | Done |
| 5d. Errors by feature group and by label sparsity | the former models and findings notebooks (now in the two notebooks), `run_errors.py` | Done, reasons still to code by hand (A13) |
| 6. Prototype: account in, risk score, similar accounts, neighbourhood graph, live data | `app/streamlit_app.py` | Partial: score and near-copies only, offline, no URL (Part C) |
