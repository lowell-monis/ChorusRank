# Comparison with published coordination detectors

Three published methods were reimplemented and run on the frozen snapshot of 6 December 2026: CooRnet, the Bluesky coordinated-bot rule of Rodríguez Farrés et al., and SybilHunter. This page explains each method, how faithful our version is and where our data forced a change, and what each found. The code is in `src/chorusrank/graph/comparisons.py`, with tests in `tests/test_comparisons.py`. The run is `uv run python scripts/run_comparisons.py`, which writes `data/processed/comparisons/2026-12-06/report.json` and one row per account in `accounts.parquet`. Comparisons against the hand-labelled gold set wait until labelling is finished.

Removed means taken down or suspended by Bluesky (the strict removal label). Across all accounts, 0.75 percent were removed, so "times the overall rate" compares each method's flagged accounts with that figure.

## CooRnet

**What it is.** CooRnet (Giglietto, Righetti, Rossi and Marino 2020) is the most widely used tool for finding coordinated link sharing. It was built for Facebook pages and groups. It flags accounts that repeatedly share the same link within a very short time of each other, where both "very short" and "repeatedly" are estimated from the data rather than fixed by hand.

**How it works, step by step.** We followed the package's R source (functions `estimate_coord_interval`, `get_coord_shares` and `build_coord_graph`, version of August 2024).

1. Keep links shared more than once.
2. Estimate the coordination interval. For each link, measure the delay of its second share. Keep the quickest 10 percent of links by that delay. For each of those, measure how long it took for more than half of its shares to happen. The interval is the median of those times.
3. Cut each link's shares into time bins one interval wide, starting at its first share. Shares that fall in a bin with another share of the same link are coordinated shares.
4. Link two accounts with a weight equal to the number of distinct links both shared in a coordinated way. Keep only links whose weight reaches the 90th percentile of all weights.
5. The connected groups of the remaining network are the coordinated groups.

**Fidelity.** Steps 1 to 5 follow the code. The package also offers URL cleaning and Louvain clustering of the final network. We use our own link normalisation from preprocessing, and report connected components, because the final networks here are too small for clustering to add anything. We ran it twice: on links alone, as the package does, and on links and near-duplicate texts together, as its general successor CooRTweet (Righetti and Balluff) allows any shared object.

**What it found.**

| | Links | Links and texts |
|---|---|---|
| Coordination interval | 2.9 seconds | 2.5 seconds |
| Accounts flagged | 12 in 4 groups | 25 in 9 groups |
| Removed by Bluesky | 5 (42 percent, 56 times the overall rate) | 6 (24 percent, 32 times) |
| Groups matching a co-activity community (Jaccard overlap at least 0.3) | 3 of 4 | 6 of 9 |

The estimated interval is under three seconds, because the quickest links in this data are shared by automated accounts almost at once. CooRnet therefore flags very few accounts, but a large share of them were removed. Every flagged account is also in our co-activity graph, and most CooRnet groups coincide with one of our communities. CooRnet is the high-precision, low-coverage end of the same idea as our co-activity graph.

## The Bluesky rule of Rodríguez Farrés et al.

**What it is.** Rodríguez Farrés, Masali and Cerquides (2025) detect coordinated bots on Bluesky in real time. A detection rule finds candidate groups, then a statistical model decides whether each group's timing looks coordinated.

**How it works.**

1. **The rule.** Three accounts form a candidate group when all three reposted the same four posts within one rolling 20-minute window.
2. **The model.** For each candidate group, the delay of every shared repost after the original post follows a mixture of two normal distributions: a coordinated one with a small spread and an organic one with a wide spread. The paper takes the priors from reposts on Bluesky during its invitation-only period, and the weight π of the coordinated component is the probability of coordination. The paper fits the model in Stan, a tool for Bayesian inference.

**Fidelity.** The rule is implemented exactly: three accounts, four common items, one window, checked at every possible window start. The model uses the paper's likelihood and priors. Instead of Stan, the posterior of π is computed on a grid of 101 values, with the per-post means and spreads integrated out by importance sampling. That gives the same posterior up to sampling error, without installing Stan. The paper adds each group's earlier common reposts. We use every item the three accounts share.

Our earlier "20-minute rule" baseline was looser than the paper in three ways. It counted links and reply targets as well as reposts. It required each pair of accounts, not all three, to share four items. And it measured the 20 minutes between the pair's shares rather than requiring one window. The new version replaces it as the faithful baseline. The old one is kept in the removal track's results under its old name, and the report should call it "a relaxed version of the rule".

**What it found.** The snapshot holds only 312 reposts, 188 of them with a time, because collection used Bluesky's search, which returns original posts. On reposts, exactly as in the paper, the rule finds no group. Applied to near-duplicate texts and links, our equivalent of "the same post", it finds 4 groups of three covering 11 accounts. The model gives all four a posterior mean of π above 0.5, and 3 of the 11 accounts were removed, 36 times the overall rate.

## SybilHunter

**What it is.** SybilHunter (Mao, Li, Luo and Lin 2022) detects sybils, fake accounts controlled by one attacker, on the Chinese platform Weibo. It combines behaviour-based classifiers with trust propagation over the social graph.

**How it works (Fig. 5 of the paper).**

1. **Credibility estimation.** A support vector machine trained on user features gives each account's credibility S1, the probability that it is benign. A logistic regression trained on pair features gives each pair's credibility S2, the probability that the two share a label. Both are trained on balanced samples of labelled accounts and pairs.
2. **Graph construction.** The social graph is reduced to strong links, pairs with at least one common neighbour. Each strong link is weighted by S2. This is the weighted strong social graph.
3. **Detection.** Trust starts at S1 and spreads over the weighted graph for about log n steps. At each step an account's trust becomes the weighted average of its neighbours' trust. Isolated accounts keep S1. Low final trust means sybil.

**Fidelity and the changes our data forced.**

- The paper's social graph is the follow graph, which our collection did not store. We use the co-activity graph, our only account-to-account network.
- The paper uses six user features. Two, the accepted incoming and outgoing follow request ratios, need follow lists and are left out. The other four are adapted:
  - the followee to follower ratio, from profile counts
  - the entropy of daily activity, using posting days where the paper uses following days
  - total forwarded records, counting reposts and quotes
  - forwarded records per forwarding day
- The paper's pair features are adapted too. Common followees become common interaction targets (accounts both mention, reply to, quote or repost). Same forwarded messages become shared near-duplicate texts and links.
- Labels are Bluesky removals, and only the training accounts of the locked split are used to fit both classifiers, so the test accounts are scored blind.

Everything else follows the paper: the classifier types, balanced sampling, 1-strong links, S2 weights, the propagation rule and its step count.

**What it found.** On the locked test set, SybilHunter reaches an average precision of 0.009 (95 percent interval 0.005 to 0.024) and a ROC AUC of 0.52, against a random 0.006 and 0.5. Our selected classifier reaches 0.068 and 0.74 on the same accounts. The user classifier alone does about as well as the full method (0.009). Propagation changes little, because only 429 of the 6,631 test accounts are in the co-activity graph.

**Why it does poorly here.** SybilHunter was built for an attack where fake accounts follow many real users, and its strongest features describe following. Without follow lists, four weak behaviour features remain, and on this data they carry little signal. This is an honest negative result. It shows that a published sybil detector does not transfer to a search-based Bluesky collection without its social graph, and that our richer profile, content and timing features are what make the difference.

## Summary

| Method | Kind | Accounts flagged or scored | Result against removal |
|---|---|---|---|
| CooRnet, links | Unsupervised, rule with estimated thresholds | 12 flagged | 42 percent removed, 56 times the overall rate |
| CooRnet, links and texts | Same | 25 flagged | 24 percent removed |
| Rodríguez Farrés, reposts | Unsupervised, rule then mixture model | 0 flagged | No data: only 188 timed reposts |
| Rodríguez Farrés, texts and links | Same | 11 flagged | 27 percent removed |
| SybilHunter | Supervised, classifiers then propagation | All accounts scored | Average precision 0.009, near random |
| Our classifier (for reference) | Supervised | All accounts scored | Average precision 0.068 |

The unsupervised coordination detectors are precise but cover a tiny fraction of the removed accounts, 5 or 6 of 241. This matches what the removal track found: most removed accounts show no coordination in our data. Whether the accounts these detectors flag are coordinated in the annotators' judgement is the question the gold set will answer.
