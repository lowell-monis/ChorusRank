# Proposal: a co-activity graph that changes over time

Status: proposal only. Nothing is implemented. It needs your decision on the questions in section 6 before any
code is written.

## 1. What the project has now, and what it cannot see

The co-activity graph is the network the project builds to find accounts that act together. Each account is a
node. Two accounts are joined by a link when, within 5 minutes of each other, they posted the same near-duplicate
text, shared the same web link, or replied to or mentioned the same account. Each such event is called a
co-action. A link's weight grows with the number of co-actions, and a shared web link or target account counts
more when few accounts share it. That rarity weight is the inverse document frequency: the logarithm of the number
of accounts divided by the number of accounts that share the item, scaled to lie between 0 and 1, so an item
shared by two accounts weighs almost 1 and an item shared by everyone weighs almost 0.

Louvain is then run on the graph. Louvain is a standard method (Blondel et al., 2008) that splits a network into
communities, groups of nodes with many links among themselves and few links to the rest. It does this by
maximising modularity, which is the share of link weight that falls inside communities minus the share expected
if the same links were placed at random. The project's Louvain is written from scratch and matches the reference
library.

Today the graph is **static**: one graph built from the whole collection period at once. A static graph treats a
group that acted together once, on one afternoon, the same as a group that acted together day after day. The
second is much stronger evidence of an organised campaign, because coincidences (two people sharing the same news
story at the same minute) rarely repeat. A static graph also cannot show when a group first appears, grows, splits
into two, joins another, or stops.

A **dynamic** (time-sliced) graph answers these questions. The collection period is cut into consecutive time
slices, a separate graph and separate communities are built for each slice, and communities are matched from one
slice to the next to follow each group through time.

## 2. What the data allows

Before choosing a slice length, I counted how the existing links are spread over time on the 6 December snapshot.

| measure | value |
|---|---|
| posts in the last 9 days, 22 to 30 October | about 31,500 of 74,467 |
| pairs of linked accounts in the static graph | 2,430 |
| pairs linked on more than one day | 132 |
| pairs linked in more than one calendar week | 108 |
| accounts in the graph | 1,435 |
| accounts linked on more than one day | 213 |
| co-actions on 29 October alone | 1,237 of about 2,740 since 1 October |

Three conclusions follow.

**Weekly slices would leave only one usable slice.** The posts were collected through Bluesky's search
interface, which returns the newest posts first. The collection is therefore heavily weighted toward the last
week before 30 October. Cut into calendar weeks, the week starting 26 October holds 1,319 of roughly 1,600
week-level links, and every earlier week holds fewer than 90. With one full slice there is nothing to match across.

**Most links happen only once.** About 5% of linked pairs (132 of 2,430) are linked again on a second day. A
life-cycle analysis will describe this small core of recurring groups. That core is exactly what is worth finding,
because repetition is the signal a static graph misses.

**Early "births" are partly a collection artefact.** Because the search interface favours recent posts, a group
that seems to appear late in October may simply have older posts the interface did not return. Births and deaths
near the start of the window must be read with this in mind, and the report must say so.

## 3. Proposed design

### 3.1 Slice length

**Main setting: one slice per day from 22 to 29 October (8 slices), in Coordinated Universal Time.** 30 October is
a partial day (collection stopped at 02:55) and is merged into 29 October. Posts before 22 October form one extra
"earlier" slice, used only to mark that a group already existed at the start of the window.

**Check: 3-day windows that move forward one day at a time** (22 to 24 October, 23 to 25 October, and so on).
Overlapping windows smooth over quiet days, so a group that skips a day is not counted as dying and being reborn.
If the main conclusions hold under both settings, they do not depend on the slice length.

**Why daily.** The link window is 5 minutes and campaigns in this data run over hours to a few days. Daily slices
are the only length that gives more than two slices with enough links to form communities. Studies of coordinated
communities over time, such as Tardelli et al. (2024) on Twitter during the 2019 United Kingdom and 2020 United
States elections, worked with data covering whole election campaigns, so they could use longer slices. Ours covers
about one active week.

### 3.2 Graph and communities in each slice

For each slice, the same graph code (`src/chorusrank/graph/coactivity.py`) is run on only the posts whose time falls
in the slice, and the same from-scratch Louvain is run on the result, keeping the best of 10 random starts. The
rarity weights are computed once over the whole snapshot, so a link's weight means the same thing in every slice.
Only communities of 3 or more accounts are kept, the same minimum the timing test already uses.

### 3.3 Following communities from one slice to the next

The matching follows Greene, Doyle and Cunningham (2010), the standard event-based method for tracking communities
through time.

A **dynamic community** is a chain of slice communities that are judged to be the same group at different times.
Each dynamic community is represented by its most recent slice community, called its front.

A new slice community C is matched to a dynamic community D when the Jaccard similarity of their member accounts is
at least a threshold called theta. The Jaccard similarity of two sets is the number of accounts in both divided by
the number of accounts in either: 1 when the sets are identical, 0 when they share no one. The main threshold is
**theta = 0.3**, with 0.2 and 0.5 as checks. Greene and colleagues let the threshold be chosen per data set; later
comparisons on synthetic networks found 0.3 worked best for this method. A lower threshold links groups that share
only a few members; a higher one splits a group into separate chains whenever many members change.

Matching is allowed to be many-to-many, which is what lets it record life-cycle events:

- **birth**: a slice community matches no existing dynamic community, so a new one starts.
- **continuation**: one slice community matches exactly one dynamic community.
- **growth or contraction**: a continuation in which the number of members changes by more than 25%.
- **merge**: one slice community matches two or more dynamic communities, which join.
- **split**: one dynamic community matches two or more slice communities, and each piece continues.
- **death**: a dynamic community finds no match for 2 slices in a row. One missing day is allowed, because a
  campaign can pause for a day.

### 3.4 What it adds to the project

**A sixth feature group, called "dynamic"**, with these features per account. Accounts outside the graph get 0, as
they do for the existing graph features.

| feature | what it measures |
|---|---|
| days with a link | number of days on which the account had at least one link |
| share of recurring partners | of the accounts it was ever linked to, the share it was linked to on 2 or more days |
| longest-lasting link | the most days any one of its links was active |
| community lifetime | number of slices its longest-lived dynamic community lasted |
| community stability | the average Jaccard similarity between consecutive slices of that dynamic community, 1 meaning the same members every day |
| merge and split events | number of merges and splits its dynamic community went through |

**New results for the report.**

1. A table of life-cycle events (births, deaths, merges, splits) per day, and a figure of how long dynamic
   communities last.
2. Whether long-lived communities are more often judged coordinated by the annotators than one-day communities,
   using the 30 hand-labelled clusters. With 30 clusters this is descriptive, not a statistical test.
3. Whether adding the dynamic feature group improves the account classifier.
4. The share of accounts removed by Bluesky among accounts in long-lived communities, compared with the share among
   all accounts, in the same form as the existing "removal rate by coordination evidence" figure.

### 3.5 How it is evaluated without leakage

Leakage means information from the test accounts reaching the model during training, which makes results look
better than they are. The design avoids it as follows.

**The existing locked test set is kept unchanged.** The project already splits accounts into training and test by
campaign group, where a campaign group is a connected piece of the static graph together with accounts that share a
near-duplicate post. Every slice graph contains only links that are also in the static graph, so a slice
community can never cross a campaign group boundary, and every dynamic community stays wholly on one side of the
split. No new grouping is needed.

**The new features use no labels.** Slicing, Louvain and matching use only post times and shared items, never
whether Bluesky removed an account.

**Posts after an account's first removal are dropped first**, the same rule the content and timing features
follow, so a feature cannot describe what happened after the outcome it predicts.

**Settings are fixed before looking at the test set.** The slice length and theta are chosen on the training
accounts only.

**The model comparison.** The selected classifier (a random forest) is trained twice with the same procedure: once
on the current five feature groups (profile, content, timing, similarity, graph) and once with the dynamic group
added. Settings are chosen by the same grouped five-fold cross-validation inside the training accounts. Both are
measured once on the locked test set by average precision, the main score of the project (the average, over the
removed accounts, of the share of removed accounts ranked at or above each one; a random ranking scores the share
of removed accounts, about 0.006). Each result carries its 95% bootstrap interval, computed by resampling whole
campaign groups 1,000 times. With 38 removed accounts in the test set, a gain smaller than the interval's width
cannot be told apart from noise, and the report would say so. The frozen scores of both models are also measured
on the hand-labelled gold set and on the accounts Bluesky removed after the snapshot, exactly as the current models
are.

## 4. Effort and risk

The code is one new module, `src/chorusrank/graph/dynamic.py` (slicing, matching, events and features), one script
`scripts/run_dynamic.py`, one notebook `09_dynamic.ipynb`, and unit tests for the matching on small built-in
examples: a merge, a split, and a death after a two-day gap. About one day of work. Running it takes a few minutes,
since each slice graph is small.

The main risk is that with only 132 recurring links the life-cycle results describe a small core and the classifier
gain is zero. The descriptive results, how many groups persist and whether persistent groups look more coordinated,
are still worth reporting either way.

## 5. Literature

- Greene, D., Doyle, D. and Cunningham, P. (2010). Tracking the evolution of communities in dynamic social
  networks. International Conference on Advances in Social Networks Analysis and Mining (ASONAM), 176 to 183. The
  matching method used here.
- Tardelli, S., Nizzoli, L., Tesconi, M., Conti, M., Nakov, P., Da San Martino, G. and Cresci, S. (2024). Temporal
  dynamics of coordinated online behavior: stability, archetypes, and influence. Proceedings of the National
  Academy of Sciences 121(20), e2307038121. Shows that coordinated communities vary in how stable they are over time
  and that static analysis can be unreliable for unstable ones, the main motivation for this proposal.
- Blondel, V., Guillaume, J.-L., Lambiotte, R. and Lefebvre, E. (2008). Fast unfolding of communities in large
  networks. Journal of Statistical Mechanics. The Louvain method.
- Rossetti, G. and Cazabet, R. (2018). Community discovery in dynamic networks: a survey. ACM Computing Surveys.
  Background on the family of methods; check the volume and pages before citing.

## 6. Decisions needed

1. **Slice length.** Daily slices with 3-day moving windows as a check, or something else?
2. **Matching threshold.** Theta = 0.3 as the main setting, with 0.2 and 0.5 as checks?
3. **Use in the models.** Add the dynamic feature group to the classifier comparison, or keep the dynamic analysis
   descriptive only (life-cycle table, lifetimes, comparison with hand labels)?
4. **Timing.** Build it before the report, or list it as future work?
