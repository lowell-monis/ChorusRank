"""
Settings for the preprocessing pipeline. Most can be overridden from the command line.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BSKY_MOD_DID = "did:plc:ar7c4by46qjdydhdevvrndac"


@dataclass
class Config:
    """
    All preprocessing settings.

    :param snapshot: str or None, snapshot folder to read, the latest when None
    :param from_mongo: bool, read live Atlas instead of the snapshot, only for debugging
    :param mongo_uri: str or None, connection string for from_mongo, MONGO_URI when None
    :param mongo_db: str, database name for from_mongo
    :param out_dir: str or None, output folder, data/processed/clean/<snapshot> when None
    :param write_mongo: bool, also write the tables to pp_ collections in Atlas
    :param repost_times: str or None, parquet from scripts/backfill_repost_times.py, found automatically when None
    :param mask_numbers: bool, replace every digit run with 0 so templates with different amounts match
    :param drop_emoji_in_norm: bool, remove emoji from norm_text, they are kept as entities
    :param min_tokens_for_hash: int, texts with fewer content words get no content_hash
    :param bucket_widths_s: tuple of int, activity bucket widths in seconds
    :param max_future_skew_s: int, created_at later than indexedAt by more than this is replaced
    :param max_backdate_s: int, created_at earlier than indexedAt by more than this is replaced
    :param n_time_slices: int, number of equal-count time slices
    :param min_valid_checks_for_negative: int, successful status checks needed before an account can be negative
    :param min_check_span_days_for_negative: float, days those checks must span
    :param strict_label_values: frozenset of str, moderation labels meaning takedown or suspension
    :param coordination_label_values: frozenset of str, moderation labels meaning spam or inauthenticity
    :param other_negative_mod_values: frozenset of str, other moderation labels that rule out a negative
    :param mod_labeler_dids: frozenset of str, labelers treated as platform moderation
    """

    snapshot: str | None = None
    from_mongo: bool = False
    mongo_uri: str | None = None
    mongo_db: str = "ChorusRank"
    out_dir: str | None = None
    write_mongo: bool = False
    mongo_out_prefix: str = "pp_"
    repost_times: str | None = None

    mask_numbers: bool = True
    drop_emoji_in_norm: bool = True
    min_tokens_for_hash: int = 4

    bucket_widths_s: tuple[int, ...] = (60, 300, 900)
    max_future_skew_s: int = 300
    max_backdate_s: int = 86_400
    n_time_slices: int = 3

    min_valid_checks_for_negative: int = 3
    min_check_span_days_for_negative: float = 2.0
    strict_label_values: frozenset[str] = frozenset({"!takedown", "!suspend", "!unspecced-takedown"})
    coordination_label_values: frozenset[str] = frozenset({
        "spam", "inauthentic", "inauthentic-account", "impersonation",
        "engagement-farming", "scam", "bot-network",
    })
    other_negative_mod_values: frozenset[str] = frozenset({
        "!hide", "!warn", "misleading", "rude", "intolerant", "threat",
    })
    mod_labeler_dids: frozenset[str] = field(default_factory=lambda: frozenset({BSKY_MOD_DID}))
