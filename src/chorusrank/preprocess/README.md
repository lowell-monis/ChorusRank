# Preprocessing

Turns the three raw collections (`events`, `profiles`, `status_history`) into clean tables that the
similarity search, the co-activity graph, and the classifiers read.

## Run

The input is the frozen snapshot in `data/snapshot/<date>`, so every run gives the same tables.

```bash
uv run python -m chorusrank.preprocess                          # latest snapshot
uv run python -m chorusrank.preprocess --snapshot 2026-12-06    # a given snapshot
uv run python -m chorusrank.preprocess --help                   # all settings
```

Output goes to `data/processed/clean/<snapshot>/`. `report.md` in that folder summarizes every step and is
worth reading after each run.

Optional:
- `--from-mongo` reads the live database instead of the snapshot. It needs `MONGO_URI` and will not
  reproduce the snapshot numbers.
- `--write-mongo` also copies the tables into `pp_*` collections in the database. It deletes those
  collections first. The source collections are never touched.
- Repost times are read from `data/processed/reposts/<snapshot>/` when
  `scripts/backfill_repost_times.py` has been run.

## Output tables

| file | one row per | contents |
|---|---|---|
| `posts` | post or repost | cleaned records with the corrected time `ts`, `norm_text` for similarity, `display_text` for reading, `content_hash` for exact copies, emoji, flags, activity buckets, `time_slice` |
| `content_groups` | distinct normalized text | exact copies after normalization, with how many accounts and posts share them and over what time span |
| `post_entities` | post and entity | cleaned links, website domains, hashtags, mentioned accounts, emoji |
| `interactions` | action between two accounts | who replied to, quoted, reposted, or mentioned whom |
| `activity_buckets` | account, time bucket, bucket width | counts per 60, 300, and 900 second interval |
| `status_timeline` | account and check day | the account's status on each daily check |
| `account_labels_raw` | account, labeler, label | labels after cancellations and expiry, marked as from moderation, another labeler, or the account itself |
| `labels` | account | targets `y_strict`, `y_sustained`, `y_coord`, `y_broad`, with the reason and the time of the first evidence |
| `accounts` | account | profile, activity summary, and labels in one row |

Co-activity edges between accounts are built later in `chorusrank.graph`, not here.

## What each step does

**Repeated records.** The collector can store one post several times, once per matching search or
once per recheck. These copies become one row, keeping the latest check and every search that matched.
Identical text from different accounts is never removed. It is grouped by `content_hash` instead,
because those copies are what the project looks for.

**Text cleanup.** Bluesky marks links and mentions inside a post with byte positions. Those spans are
replaced by the placeholders `xxurlxx` and `xxmentionxx` before anything else changes the text, so the
positions stay correct. Links and mentions without markers are caught by pattern matching. Then
invisible characters are removed, emoji are moved to their own list, styled letters such as bold or
full-width text become plain letters, case is ignored, punctuation is removed, and every number becomes
`0`. As a result two scam posts that differ only in the amount, the link, or the emoji get the same
`norm_text`. Posts with fewer than 4 real words get no `content_hash`, so short replies like "lol" do
not form huge groups.

**Links.** Links come from link markers, the `urls` field, and link preview cards. Each is reduced to
one standard form, with no `www.`, no tracking parameters such as `utm_source`, no `#section` part, and
no trailing slash, so one link shared with different tracking codes counts once. Link shorteners such
as bit.ly are flagged.

**Times.** `created_at` is set by the posting app and can be wrong or faked. Bluesky's own
`indexedAt` records when the server saw the post. When `created_at` is more than 5 minutes after
`indexedAt`, or more than a day before it (old posts imported from other sites), `indexedAt` is used and
the row is flagged. Otherwise imported posts would look like sudden bursts.

**Deleted posts.** Deleted posts stay in every table, because the activity happened and deleting after
a burst is itself a pattern. `text_status` says whether the text was saved before deletion. Only posts
with text are used for similarity. Edited posts also keep a hash of their earlier text.

**Labels.** Each target is 1, 0, or unknown.

- `y_strict` is 1 when the account was taken down or suspended, seen either in the daily checks or as a
  takedown or suspension label (`!takedown`, `!suspend`, `!unspecced-takedown`) from Bluesky's moderation service.
- `y_sustained` is 1 for a `y_strict` account that was not active again at its last successful check.
  A takedown Bluesky later reversed is unknown here, because it may have been a mistake corrected on appeal.
- `y_coord` is 1 for `y_strict` or a moderation label such as spam, impersonation, or inauthentic.
- `y_broad` is 1 for `y_coord` or when the account ended deactivated or deleted and never came back.
- 0 needs at least 3 successful checks over at least 2 days, always active, and no negative moderation
  label. Everything else is unknown, with the reason in `label_state`.

Labels an account puts on itself are ignored, a later label that cancels an earlier one removes it,
failed checks count as missing, and accounts that deactivate and come back are unknown. `label_first_ts`
is the time of the first positive evidence. Features must only use activity before it.

Only labels from the moderation labelers in `mod_labeler_dids` count for `y_coord`. The profile
`label_flag_spam` and the collector's `SPAM_LABEL` status match label names loosely and from any labeler,
so they are kept as columns but are not evidence. An account whose only sign is `SPAM_LABEL` is
`unknown_unverified_spam_label`. The collector's `label_broad_inauthentic` flag fires on any deactivation,
so `y_broad` uses the status history instead.

**Status history.** `status_history` holds one document per account. The account's history is rebuilt
from `initial_status` at `first_checked_at`, each entry of `transitions` at its `timestamp`, and the
current status at `last_checked_at`. Older exports with one document per check are still read. A
transition records a change, not a check, so successful checks are counted this way:

- `check_count` counts every probe, failed ones included, and every status change is a transition. When
  no failed status appears in the history, every probe succeeded, so `check_count` is used.
- Otherwise only the distinct days with an observed successful status count, which is a lower bound.
- A snapshot rewound with `--before` moves `last_checked_at` to the cutoff and estimates `check_count`
  from the share of the checking period before the cutoff, assuming evenly spaced checks. Such records
  have `check_count_estimated` set.

`valid_checks_source` in `labels` says which rule was used.

**Slices.** `time_slice` splits posts into three periods T1 to T3 with equal post counts, used to test
whether a model trained on two periods works on the third.

All thresholds are in `config.py` and most can be changed from the command line.

## Known label issues

The per-account status history, the profile spam flag in `y_coord`, and the collector's broad flag in
`y_broad` are fixed as described above. Tests are in `tests/test_labels.py`.

The collector's `SUSPENDED_LABEL` status and `label_strict_takedown` flag come from a loose match on label
names from any labeler, while the profile still loads. Since 13 December 2026 neither counts toward `y_strict`.
The profile's `label_flag_takedown` and `label_flag_suspend` come from the same loose match and no longer count
either. They are kept as columns, a `SUSPENDED_LABEL` check counts as neither active nor removed, and a takedown
or suspension label from Bluesky's own moderation service still counts through `has_strict_mod_label`. Two
accounts carried Bluesky's `!unspecced-takedown` label, which only the loose flags used to catch, so it was added
to the verified takedown labels and both stay positive.
