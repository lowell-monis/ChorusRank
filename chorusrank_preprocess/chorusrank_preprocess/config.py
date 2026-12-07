"""Settings for the preprocessing pipeline. Override any of these from the CLI."""
from __future__ import annotations

from dataclasses import dataclass, field

# Bluesky's own moderation service. Labels from other labelers are kept but
# reported separately, because third-party labelers vary in quality.
BSKY_MOD_DID = "did:plc:ar7c4by46qjdydhdevvrndac"


@dataclass
class Config:
    # ---- source -----------------------------------------------------------
    mongo_uri: str | None = None
    mongo_db: str = "ChorusRank"
    events_coll: str = "events"
    profiles_coll: str = "profiles"
    status_coll: str = "status_history"
    jsonl_dir: str | None = None          # alternative source (offline JSONL copies)

    # ---- output -----------------------------------------------------------
    out_dir: str = "data/processed"
    write_mongo: bool = False             # also write pp_* collections back
    mongo_out_prefix: str = "pp_"

    # ---- text normalization ----------------------------------------------
    mask_numbers: bool = True             # "win 500 now" == "win 750 now"
    drop_emoji_in_norm: bool = True       # emoji kept separately as entities
    min_tokens_for_hash: int = 4          # shorter texts get no content_hash

    # ---- time ------------------------------------------------------------
    bucket_widths_s: tuple[int, ...] = (60, 300, 900)
    # created_at is client-set. If it disagrees with the server's indexedAt by
    # more than these amounts, indexedAt is used instead and the row is flagged.
    max_future_skew_s: int = 300
    max_backdate_s: int = 86_400          # older = archive import / backfill
    n_time_slices: int = 3

    # ---- co-activity ----------------------------------------------------
    coactivity_windows_s: tuple[int, ...] = (60, 300, 900)
    coactivity_keys: tuple[str, ...] = (
        "content_hash", "url", "repost_target", "quote_target", "reply_target",
    )
    max_accounts_per_window: int = 50     # denser windows = viral, skipped & counted

    # ---- labels -----------------------------------------------------------
    min_valid_checks_for_negative: int = 3
    min_check_span_days_for_negative: float = 2.0
    strict_label_values: frozenset[str] = frozenset({"!takedown", "!suspend"})
    coordination_label_values: frozenset[str] = frozenset({
        "spam", "inauthentic", "inauthentic-account", "impersonation",
        "engagement-farming", "scam", "bot-network",
    })
    other_negative_mod_values: frozenset[str] = frozenset({
        "!hide", "!warn", "misleading", "rude", "intolerant", "threat",
    })
    mod_labeler_dids: frozenset[str] = field(
        default_factory=lambda: frozenset({BSKY_MOD_DID})
    )