# Course methods and where they fit in ChorusRank

This document maps the material of CSE 881 (Data Mining, Fall 2026, lectures 1 to 20) onto the ChorusRank pipeline. For each topic it says whether the project already uses it, where it would fit if not, and which published work supports it. It ends with a proposal for anomaly detection, as the user asked. It was written from the lecture slides and the two study guides in the course folder.

The pipeline has these stages, referred to below by name:

1. **Collection and snapshot.** Search-based collection, daily status checks, and the frozen export of 6 December.
2. **Preprocessing.** Cleaning, timestamps, normalised text, and labels from removals.
3. **Similarity.** Near-duplicate search with MinHash and locality-sensitive hashing.
4. **Graph.** The co-activity graph and Louvain communities.
5. **Timing test.** Permutation test of cluster timing, with the Benjamini-Hochberg correction.
6. **Features.** Five groups: profile, content, timing, similarity and graph.
7. **Removal models.** Classifiers, anomaly detectors and rules trained and tested on removals.
8. **Propagation.** ChorusRank variants and the pair model.
9. **Comparisons.** CooRnet, the Rodríguez Farrés rule and SybilHunter.
10. **Gold set.** Hand labels, agreement and weighting.
11. **Extension and final models.** Calibration, stacking, human review, imbalance methods and feature selection.

## 1. Topics already used, and how to describe them in the report

| Lecture | Topic | Where the project uses it |
|---|---|---|
| 1 | Data quality, noise types | Preprocessing: timestamp repair, deleted and edited posts, duplicate records. Labels: removals as noisy labels, half of them later reversed. |
| 1 | Learning with noisy labels | The label noise check (`report_analysis.ipynb`), the four label definitions, and the gold set as clean labels. |
| 2 | Missing values | Missing timestamps (124 records), profiles that failed to load (median filling in SybilHunter's ratio), unknown labels treated as negative or dropped. |
| 2 | Deduplication and near-duplicate detection | Exact copy groups and near-duplicate clusters. |
| 3 | Feature transformation, discretization | Text normalisation, shingling into five-character pieces, time binning in the timing test and CooRnet. |
| 4 | Curse of dimensionality, feature selection, mutual information | Feature-group comparison now. Mutual information filters are planned for the final models. |
| 4 | Principal component analysis | The reconstruction-error anomaly detector. |
| 6 | Similarity measures, Jaccard, locality-sensitive hashing, MinHash | The similarity stage, written from scratch. Jaccard also matches communities across methods (Greene et al. 2010). |
| 7 | Regularisation (ridge, lasso) | L2-penalised logistic regression now. L1 (lasso) selection is planned for the final models. |
| 9 | Decision trees, model selection and evaluation, cross-validation | Random forest and gradient boosting. Grouped five-fold cross-validation for model selection, and a locked test set used once. |
| 11 | Support vector machines | SybilHunter's user classifier. |
| 12 | Graph data, adjacency matrices, label propagation | ChorusRank is label propagation with a restart term: scores spread over the normalised adjacency matrix. |
| 16 to 19 | Clustering | Louvain community detection (Blondel et al. 2008), a clustering of the graph. |
| 19 | Mixture models and expectation-maximisation | The Rodríguez Farrés two-component mixture of share delays. |
| 20 | Anomaly detection, base rate fallacy | Four detectors in the removal models. The base rate fallacy explains why precision is low with 0.75 percent positives. |

## 2. Course topics the project could add, and where

**Expectation-maximisation for label noise (lecture 2 and lecture 19).** The positive-unlabelled setting can be modelled as a mixture: unlabelled accounts are a mix of hidden positives and true negatives. Elkan and Noto (2008) show that, if labelled positives are a random sample of all positives, a classifier trained to separate labelled from unlabelled accounts differs from the true one only by a constant factor, the labelling frequency. That constant can be estimated on held-out positives. Bekker and Davis (2020) survey the methods. *Where:* removal models, as a corrected score, and the extension stage. *Evaluation:* compare the corrected and uncorrected scores against gold labels.

**Co-teaching style filtering of noisy labels (lecture 1).** Two models are trained, and each removes from the other's training data the examples it finds hardest to fit, because those are most likely mislabelled. A simple version suits our data: train two different classifiers on removals and drop from training the removed accounts both score lowest. These are likely wrong or reversed removals. *Where:* removal models, as an extra experiment on label noise. *Evaluation:* test average precision on accounts whose removal was not reversed, and against gold labels.

**Feature selection (lecture 4) and lasso (lecture 7).** The filter, wrapper and embedded methods planned for the final models (Guyon and Elisseeff 2003), each fitted inside cross-validation folds only.

**Rule-based classifiers (lecture 10).** RIPPER (Cohen 1995) learns short if-then rules that a moderator can read, and the lecture notes it handles imbalanced classes well. *Where:* final models, as an interpretable baseline beside the forest. *Evaluation:* the same grouped test set and precision-based measures. The value is a readable rule list for the report, such as "account younger than one day and over half its links to Telegram".

**Graph classification and graph neural networks (lecture 12).** Label propagation uses only the graph. A graph neural network also uses node features by repeatedly averaging each account's features with its neighbours' (message passing). Only about 1,400 of 32,000 accounts are in the graph and few have neighbours, so a graph neural network would mostly fall back to the plain classifier. We recommend describing it as future work rather than building it.

**Association analysis (lecture 13).** Frequent itemset mining over accounts' shared items (links, hashtags, near-duplicate texts) finds item sets that many accounts share. Those are the campaign "kits" a scam operation reuses. *Where:* a descriptive analysis of the largest communities and CooRnet groups. *Evaluation:* support and confidence of the rules, read alongside the gold labels of the accounts involved.

**Sequential pattern mining (lecture 14).** Mining frequent action sequences, such as post a link, then reply to a large account, then repost, could reveal scripted behaviour. *Where:* the features stage, as new timing features. The search-based collection sees too few actions per account (most accounts have one record), so we recommend this as future work.

**Frequent subgraph mining (lecture 15).** Recurring shapes in the co-activity graph, such as complete triangles versus stars, could be counted per community. The network drawings in `report_analysis.ipynb` already describe these shapes by eye. Counting triangles and stars per community is a cheap version that could become graph features.

**Clustering methods (lectures 16 to 19).** DBSCAN (Ester et al. 1996) finds dense groups and marks the rest as noise. Applied to account feature vectors, it would find groups of accounts with near-identical profiles, a sign of mass-created accounts, without needing any shared post. *Where:* a new account-similarity view beside the co-activity graph. *Evaluation:* removal and gold-label rates inside dense clusters against the noise points. Spectral clustering on the co-activity graph can serve as a check on Louvain's communities, compared by Jaccard matching.

**Time series (lecture 8).** Daily counts of posts and links per community could be checked for bursts against an autoregressive baseline. This connects to the time-sliced graph proposal in `docs/dynamic_graph_proposal.md`.

## 3. Anomaly detection: which detectors, what they find, how to evaluate them

Lecture 20 groups anomaly detectors into four families. The project already runs one from each of three families, and the fourth adds a fifth detector.

| Family (lecture 20) | Detector | Status | What it would flag in our data |
|---|---|---|---|
| Proximity, distance based | Distance to the k-th nearest neighbour | Running | Accounts whose feature vector is far from everyone, such as extreme posting rates or extreme follow ratios |
| Proximity, density based | Local outlier factor (Breunig et al. 2000) | Running | Accounts in a sparse spot relative to their neighbours, even inside a busy region |
| Clustering based | One-class support vector machine, or support vector data description (Tax and Duin 2004) | **To add** | Accounts outside a boundary drawn around most accounts, with a kernel allowing an irregular boundary |
| Reconstruction based | Principal component analysis reconstruction error | Running | Accounts whose combination of features is unusual, even when each feature alone is ordinary |
| Model based, isolation | Isolation forest (Liu, Ting and Zhou 2008) | Running | Accounts that random splits isolate quickly, which means few accounts share their values |

**What the results so far show.** The detectors reach average precision between 0.009 and 0.021 against removals, against 0.068 for the supervised forest. On the gold set, the isolation forest ranks coordinated accounts with a ROC AUC of 0.88 but an average precision of only 0.13. It separates the two classes broadly, but does not put coordinated accounts at the very top. The lecture's base-rate argument explains why. With 0.75 percent positives, even a detector with a low false-alarm rate flags mostly normal accounts. Chandola, Banerjee and Kumar (2009) make the same point in their survey: an anomaly is defined by the data, and the rare class we care about need not be the unusual one.

**What to do.**

1. **Separate "unusual" from "coordinated".** Scam accounts are often not unusual individually: they are many near-identical, ordinary-looking accounts. That is why individual-account detectors miss them. A group-level anomaly score fits the problem better. Examples are the number of accounts sharing an almost identical feature vector, or a DBSCAN cluster's density. We propose adding one such group-level detector.
2. **Run every detector on each feature group separately.** An account may be ordinary in its profile but extreme in its timing. Scoring each group gives five scores per detector and shows which kind of unusualness relates to removal and to coordination.
3. **Evaluate on the gold labels with the population weights.** Use weighted average precision and ROC AUC, with a bootstrap interval, plus precision at a fixed alarm budget, for example the top 1 percent. A moderator can review that many accounts, and it makes the base-rate problem visible.
4. **Feed every detector into the extension stage**, calibrated like the classifiers, as the user asked. Even a weak detector can add to a combined score if its errors differ from the classifier's. The combiner's weights will show whether it does.

## References for this document

All references are listed with full details in the report guide. The ones used here are:

- Blondel et al. 2008 (Louvain)
- Bekker and Davis 2020
- Breunig et al. 2000 (local outlier factor)
- Chandola, Banerjee and Kumar 2009
- Cohen 1995 (RIPPER)
- Elkan and Noto 2008
- Ester et al. 1996 (DBSCAN)
- Greene, Doyle and Cunningham 2010
- Guyon and Elisseeff 2003
- Liu, Ting and Zhou 2008
- Tax and Duin 2004
