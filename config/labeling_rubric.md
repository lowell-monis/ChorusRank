# ChorusRank: Gold Set Labeling Rubric

To ensure rigorous, non-circular evaluation for CSE 881, we label a sample by hand, 30 near-duplicate clusters and 120 accounts for the presentation, extended toward 60 clusters and 240 accounts for the report. The labels do not depend on Bluesky's moderation.

---

## 1. Class Definitions

### Class 1: `INAUTHENTIC_COORDINATED`
An account exhibiting clear behavioral evidence of automated, synchronized, or coordinated campaigning.
* **Positive Indicators:**
  - Posting identical or near-verbatim text templates across different accounts with minimal time lag.
  - Accounts with random alphanumeric handles or automated naming patterns exclusively pushing specific redirect links (`t.me/`, airdrop claims, phishing recovery).
  - Repost/amplification-only activity targeted at promoting a single external entity or scam campaign without organic human dialogue.
* **Strict Non-Circularity Rule:**  
  Do **NOT** label an account as inauthentic solely because MinHash or Louvain clustered it. Ground labels in **external post evidence**, account history, and human inspection.

### Class 2: `ORGANIC_BENIGN`
An ordinary social media user.
* **Positive Indicators:**
  - Conversational, context-dependent text (replies to friends, personal opinions, jokes, questions).
  - Varied interests, distinct vocabulary, and organic posting intervals.
  - Active profile customization with genuine follower/following interactions.

### Class 3: `UNCERTAIN`
Accounts where human annotators cannot reach consensus or evidence is ambiguous (e.g., automated news RSS bots, promotional artist accounts, single-post dormant accounts). Excluded from primary binary F1 calculation or evaluated as a separate category.

---

## 2. Cluster Labels

A cluster is a group of near-identical posts from two or more accounts. Judge the group as a whole.

* `COORDINATED`: the accounts act together. Signs are the same template with small edits, posts minutes or seconds apart, the same link or target account, new or look-alike accounts, or a reply pile-on.
* `NOT_COORDINATED`: the text matches for an innocent reason. Common cases are
  - many outlets or readers posting the same news headline or article title
  - a famous quote, song lyric, or meme phrase
  - one organisation's several accounts, or one bot's feed (an alert or RSS bot) cross-posted
  - a template people fill in by hand, such as a game result or a share button
* `UNCERTAIN`: the evidence points both ways. Say why in notes.

Shared text alone is not enough for `COORDINATED`. Look for timing, targets, or account signs as well.

## 3. Hard Cases for Accounts

* A news outlet or an alert bot posting headlines is `ORGANIC_BENIGN` for this task, even though it is automated. The question is coordination, not automation.
* An account with one or two records and nothing else to go on is usually `UNCERTAIN`.
* An account pushing a scam alone, with no sign of partners, is `UNCERTAIN` unless its posts match other accounts.

## 4. Annotation Protocol

1. `uv run python scripts/run_gold.py sample` draws 30 clusters and 120 accounts and writes `annotator_1.xlsx`, `annotator_2.xlsx`, and `key.csv` to `data/processed/gold/<snapshot>/`.
2. Each annotator fills only their own file, without seeing the other's. Do not open `key.csv`, which holds the strata and Bluesky's removal status.
3. Calibrate on the first 5 clusters and 10 accounts together, discuss the differences, then label the rest alone.
4. Judge from the pack first. Open the live profile only when unsure and write yes in `opened_live_profile`, because the live page can show that Bluesky removed the account.
5. `uv run python scripts/run_gold.py score` reports Cohen's kappa, the agreement beyond chance, for clusters and accounts, with a 95% interval, and writes `adjudication.xlsx`. Agreed labels are filled in already.
6. Settle each blank label in `adjudication.xlsx` together or with a third person, then run `score` again. It reports labels per stratum, population shares weighted by inclusion probability, and how many coordinated accounts Bluesky removed.
7. Record the time spent. It goes in the report.
8. `uv run python scripts/run_gold.py evaluate --label y_strict_known_only` compares the settled labels with the pipeline, weighted back to the population: the share of coordinated clusters among those that passed or failed the timing test, how well each account score ranks coordinated accounts (the classifier alone, the ChorusRank propagation variants, the isolation forest), and the precision and recall of Bluesky removal, the 20-minute rule, shared near-duplicate clusters, and co-activity graph membership. Run `run_models.py --label y_strict --unknown drop` and `run_propagation.py --label y_strict_known_only` first; `--label y_strict` uses the run that counts unknown accounts as negative instead.
