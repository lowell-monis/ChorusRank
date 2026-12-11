# Design: from removal labels to coordination labels

This document describes how the project moves from Bluesky's removals, which are only a rough guide to coordination, to coordination labels for every account, and how the final models are trained and tested without circular reasoning. Nothing here has been run. Every step that reads the hand-labelled gold set waits until the annotators finish labelling. The code is written so that it handles any number of gold batches.

## 1. The five tracks

The project keeps every earlier analysis and adds new ones beside it. Each track answers a different question, and the report presents all five.

1. **Removal track (kept as is).** The classifiers, anomaly detectors, rules and ChorusRank variants trained and tested against Bluesky's removals, with the grouped split. It answers the question: can account behaviour predict what Bluesky acts on? Removal is a noisy guide, since half of the removals were later reversed, but it is the only label available for every account.
2. **Field-standard track (new).** This is the common approach in the research literature: detect coordination without labels, then check a sample by hand. Three published detectors run on the same snapshot: CooRnet (Giglietto et al. 2020), the Bluesky rule and mixture model of Rodríguez Farrés et al. (2025), and SybilHunter (Mao et al. 2022). Our own timing test and co-activity communities run beside them. Each detector's flagged accounts are compared with the removals now, and with the hand labels once labelling is done. Gold accounts drawn from the detectors' flags are the "manual validation of a sample" that this approach calls for.
3. **Gold track.** The two annotators' settled labels are the ground truth for coordination. Every method from tracks 1 and 2 is measured against them, with each item weighted by the inverse of its chance of being drawn (Horvitz-Thompson weighting).
4. **Extension track.** The gold labels are extended to every account with calibrated scores and human review, as described in section 2.
5. **Final model track.** The earlier models are rerun on the extended labels, with removal now one feature among many, a clean grouped split, imbalance methods and feature selection, as described in section 4.

## 2. Extending the gold labels to every account

**Every model feeds the extension.** The user asked that all earlier models are used. The following score every account:

- the logistic regression, random forest, gradient boosting and RIPPER classifiers, each on profile features only and on all five feature groups. RIPPER (Cohen 1995, from the course's rule-based classifier lecture) learns if-then rules. Its rules are kept in plain words and reused by the prototype as explanations of why an account was flagged
- the four anomaly detectors: isolation forest, nearest-neighbour distance, local outlier factor and reconstruction error
- the 20-minute rule and the shared near-duplicate flag
- every ChorusRank variant from V1 to V7
- the pair model
- CooRnet, the Rodríguez Farrés rule and mixture, and SybilHunter

**Step 1: calibrate each score on the gold labels.** A raw score is only a ranking. Calibration turns it into a probability of coordination by fitting a map from score to the share of gold accounts judged coordinated at that score. Two standard maps are used. Platt scaling (Platt 1999) fits a logistic curve and suits small samples. Isotonic regression (Zadrozny and Elkan 2002) fits any increasing step function and needs more data. Niculescu-Mizil and Caruana (2005) compare the two. Each gold account carries its Horvitz-Thompson weight in the fit, so the calibrated probabilities describe the population, not the sample. Each calibration is checked by grouped cross-validation over the gold accounts, with whole near-duplicate groups held out together. The check reports the Brier score and a reliability curve against held-out gold labels.

**Step 2: combine the calibrated scores.** A logistic regression with an L2 penalty, called the combiner, takes every model's calibrated probability as input and the gold label as target. This is stacking (Wolpert 1992), done as described in section 3. Its output is one coordination probability per account.

**Step 3: human review of the uncertain accounts.** The accounts whose combined probability is closest to 0.5, where the models are least sure, go to the annotators in batches of fixed size. This is uncertainty sampling, the simplest form of active learning (Settles 2009). These accounts are not a random sample, so each review batch is recorded as its own stratum with a known selection rule. They help train later rounds but are never mixed into the weighted population estimates. Each new batch of gold labels refits steps 1 and 2.

**Step 4: the extended label.** Every account gets the combined probability. Accounts above a cut-off chosen on held-out gold labels are labelled coordinated. The cut-off maximizes F1 or matches a precision target, decided before looking at the test results. Human-reviewed accounts keep their human label. The report gives how well the extended labels agree with held-out gold labels: Cohen's kappa, precision and recall, each with a bootstrap interval.

## 3. Stacking without leakage

The combined probability is used as an input to later models only through out-of-fold predictions. The rules below are enforced in code and checked by a test.

1. **Grouped folds.** The gold accounts are split into five folds by campaign group, so every member of a near-duplicate group or co-activity component sits in the same fold.
2. **Out-of-fold probabilities.** For fold k, the calibrations and the combiner are fitted on the other four folds only, and the accounts of fold k receive their probability from that fit. Every gold account's probability therefore comes from a model that never saw its label. Accounts outside the gold set receive the average of the five fold models' predictions. None of those models saw their label either, since they have no label.
3. **The base scores themselves are out of fold.** Classifier scores used as inputs are the out-of-fold scores already produced by the removal track, so no input was trained on the account it scores.
4. **The target decides whether the probability may be a feature.** The probability is a feature only when the target is the human gold label. It is never a feature when the target is the extended label, because the extended label is that same probability cut at a threshold, and predicting it from itself is circular.
5. **The test.** `tests/test_stacking.py` will build a small synthetic gold set with planted groups, run the stacking, and check that no account's probability changes when its own label, or any label in its group, is flipped. This is the definition of "never saw its label".

## 4. Final models on the extended labels

**The leakage plan (both options approved by the user).**

- **(A) Headline result.** Final models are measured only against held-out human gold labels. The extended labels may be used for training but never for the headline score.
- **(B) Supporting result.** Final models are trained and tested on the extended labels, with every feature that helped build those labels removed: the similarity and graph features and the detector scores. What remains shows whether profile, content and timing alone predict the extended label.

Both are reported side by side.

**Removal becomes a feature.** The strict removal flag, and whether it was later reversed, become two input features. They are not the target. Removal can only be used for accounts whose removal happened before the end of the feature window, which is already enforced by `label_first_ts`.

**Class imbalance.** The current classifiers already use class weighting (`class_weight="balanced"` in scikit-learn). This gives each positive account as much total weight as all negatives together. RIPPER cannot weight classes, so it undersamples negatives inside each training set instead, keeping 5 or 20 negatives per positive, a setting chosen on validation folds. The final track compares four standard approaches, each applied only inside training folds, so the validation and test accounts are never resampled:

- random undersampling of negatives
- SMOTE oversampling (Chawla et al. 2002), which creates synthetic positives between real neighbours
- class weights
- cut-off tuning on validation scores

He and Garcia (2009) review these methods. Results are reported with average precision, precision at k and F1, which focus on the rare class.

**Feature selection.** Three families of method are used, each fitted inside the cross-validation folds only (Guyon and Elisseeff 2003):

- **Filter methods** rank features before any model is trained: mutual information with the label, and removal of one feature from each highly correlated pair.
- **Wrapper methods** search over feature subsets using a model: recursive feature elimination with cross-validation.
- **Embedded methods** select while training: an L1 penalty on logistic regression, and impurity and permutation importance from the forest.

The report compares the features each method keeps and the test results with each chosen set.

## 5. The pair model fix (design)

**The weakness.** The pair model was trained on 990 pairs drawn from inside labelled near-duplicate groups, whose accounts may have acted hours or days apart. Only 83 of those pairs are links in the co-activity graph, which also requires the 5-minute window. It is then applied to the 2,430 graph links. So it is trained on one kind of pair and used on another.

**The fix.** Train and apply on the same kind of pair: links of the co-activity graph. A link's label comes from the gold set: positive when both accounts are judged coordinated, or both belong to a cluster judged coordinated, and negative when the annotators judged the shared cluster not coordinated, or one account coordinated and the other not. Links with no gold information are not used for training. Evaluation holds out whole co-activity components, so no link of a held-out group is seen in training, and is reported on links only. If too few links carry gold labels, the report says so, and the gold batches still being labelled can target graph links to add more.

## 6. Twitter's influence operation data

Twitter released datasets of accounts tied to state-backed influence operations until 2021. They are not used for training here, for three reasons. They come from a different platform and period. They hold political campaigns, not crypto scams. And the public release hashes the identities of small accounts, with new researcher access now closed. They could test the field-standard track's detectors on a different kind of campaign, but that needs a matched sample of ordinary accounts, which cannot be collected before the deadline. The report lists this as future work.
