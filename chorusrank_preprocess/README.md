# ChorusRank preprocessing

Turns the three MongoDB collections in `ChorusRank` (`events`, `profiles`,
`status_history`) into clean, joined tables for the similarity-search, graph
and classification stages.

## Run

```bash
pip install -r requirements.txt
export MONGO_URI='mongodb+srv://<user>:<password>@<your-cluster>.mongodb.net/?authSource=admin'

python -m chorusrank_preprocess --out data/processed              # Parquet files
python -m chorusrank_preprocess --out data/processed --write-mongo # + pp_* collections
python -m chorusrank_preprocess --help                             # all settings
```

Run it from the folder that contains `chorusrank_preprocess/`. Full data takes
about a minute plus download time. `data/processed/report.md` summarizes every
step; read it after each run.

Tests (no database needed): `python -m pytest tests -q`. They run the whole
pipeline on a synthetic copy of your schema in `tests/make_fixture.py`.

## Outputs

| file | one row per | what it is for |
|---|---|---|
| `posts` | record (post or repost) | cleaned events: `ts`, `norm_text`, `display_text`, `content_hash`, `emoji`, flags, `bucket_*s`, `time_slice` |
| `content_groups` | normalized text | exact duplicate groups: accounts, posts, time span. `cross_account` groups are the obvious copy-paste cases |
| `post_entities` | post × entity | canonical URLs, domains, hashtags, mentioned DIDs, emoji |
| `interactions` | link | directed account→account edges: reply, quote, repost, mention |
| `activity_buckets` | account × bucket × width | per-interval counts at 60 / 300 / 900 s |
| `coactivity_edges` | account pair × window | pairs that hit the same text, URL, repost, quote or reply target within the window. Input for your own graph and community detection |
| `status_timeline` | account × check day | normalized re-check results |
| `account_labels_raw` | account × labeler × value | labels after negation and expiry, tagged `moderation` / `third_party` / `self` |
| `labels` | account | fused targets `y_strict`, `y_coord`, `y_broad`, `label_state`, `label_evidence`, `label_first_ts` |
| `accounts` | account | profile + activity summaries + labels, with coverage flags |

## What each step does

**Record dedup.** Several rows for one `event_id` (matched by several
queries, or collected twice) become one row, keeping the latest check and the
union of matched queries. Identical text from *different* accounts is never
removed; it is grouped under `content_hash`, because those copies are the
signal you are looking for.

**Text normalization.** Link and mention facets are replaced using their
UTF-8 *byte* offsets, before anything else changes the text. Regexes catch
links and mentions without facets. Then: invisible characters removed, emoji
pulled out into their own list, NFKC (folds 𝐛𝐨𝐥𝐝 and ｆｕｌｌｗｉｄｔｈ letters),
case folding, punctuation stripped, digit runs masked to `0`. So
`‼️ BREAKING 619 reasons ➡️ site.com/a?utm=1` and
`🔥 breaking 338 reasons site.com/b` produce the same `norm_text`. Posts with
fewer than 4 content tokens get no `content_hash` so "lol" doesn't form a giant
group. Use `norm_text` as the input to your MinHash shingling.

**Entities.** URLs come from link facets, the `urls` field and link-card
embeds. They are canonicalized (no `www.`, tracking parameters, fragments or
trailing slashes), so one link shared with different `utm_` codes is one value.
Link shorteners are flagged.

**Timestamps.** `created_at` is set by the client. When it is more than 5
minutes ahead of Bluesky's `indexedAt`, or more than a day behind it (archive
imports), `indexedAt` is used and the row is flagged (`ts_source`,
`is_backdated`, `is_future_dated`). Without this, imported posts would appear
as fake bursts.

**Co-activity.** For each shared target, account pairs acting within the window
of each other are counted, using a sliding window so bucket edges never split a
burst. Windows with more than 50 accounts (viral content) are skipped and
counted in the report.

**Deleted content.** Deleted posts stay in every table, because the activity
happened and deleting after a burst is itself a pattern. `text_status` says
whether text was captured before deletion; only rows with text are used for
similarity. Edited posts keep a hash of the earlier text too
(`prev_content_hash`).

**Sparse labels.** Each target is 1, 0 or NaN (unknown):

- `y_strict`: takedown or suspension (re-check status, `!takedown`/`!suspend`
  from Bluesky moderation, or profile flags).
- `y_coord`: `y_strict` or a moderation label such as `spam`,
  `impersonation`, `inauthentic`.
- `y_broad`: `y_coord` or the account ended deactivated/deleted and never
  came back.
- 0 only if the account had ≥3 successful checks over ≥2 days, was always
  active and has no negative moderation label. Everything else is NaN, with the
  reason in `label_state`.

Self-labels (such as `!no-unauthenticated`) are ignored, negated labels cancel
earlier ones, failed checks (5xx, 429) count as missing rather than as an
outcome, and accounts that deactivate and come back are unknown, not positive.
`label_first_ts` is the earliest positive evidence. Build features only from
activity before it to avoid leaking the label.

**Slices.** `time_slice` (T1–T3, equal post counts) and `primary_query_tag`
give the three or more time and topic slices for the evaluation. The report
shows how many labeled accounts fall in each.

All thresholds are in `chorusrank_preprocess/config.py` and most are CLI flags.
