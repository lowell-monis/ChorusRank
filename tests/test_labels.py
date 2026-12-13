"""
Checks that targets are built from the per account status history the collector stores, that successful check
counts come only from fields that record checks, and that y_coord and y_broad follow the documented rules.
"""

import math

import pandas as pd

from chorusrank.preprocess.config import BSKY_MOD_DID, Config
from chorusrank.preprocess.labels import (collect_account_labels, fuse_labels, label_summary, resolve_labels,
                                          status_category, status_summary, status_timeline)

NOW = pd.Timestamp("2026-12-06T12:00:00Z")
PROFILE_FLAGS = ("label_flag_takedown", "label_flag_suspend", "label_flag_spam")


def change(start, end, ts, labels=(), err=None):
    """One stored transition."""
    return {"from_status": start, "to_status": end, "from_category": None, "to_category": None,
            "timestamp": ts, "date": ts[:10], "labels": list(labels), "error_name": err}


def account(did, status="ACTIVE", first="2026-11-01T00:00:00Z", last="2026-11-10T00:00:00Z", check_count=10,
            initial="ACTIVE", transitions=(), raw_labels=(), **extra):
    """One per account status_history document as the collector stores it."""
    return {"did": did, "handle": f"{did}.test", "status": status, "status_code": 200, "error_name": None,
            "error_message": None, "raw_labels": list(raw_labels), "label_values": [],
            "label_strict_takedown": False, "label_broad_inauthentic": False, "label_churn": False,
            "is_self_declared_bot": False, "is_bot_labeled": False, "label_category": "ACTIVE_CLEAN",
            "checked_at": None, "check_date": None, "first_checked_at": first, "last_checked_at": last,
            "check_count": check_count, "initial_status": initial, "initial_category": None,
            "transitions": list(transitions), **extra}


def run(status_docs, profiles=None):
    """Run the label steps of the pipeline and return the targets indexed by did."""
    cfg = Config()
    status = pd.DataFrame(status_docs)
    dids = sorted({d["did"] for d in status_docs})
    prof = pd.DataFrame(profiles or [{"did": d, "raw_labels": [], **{c: False for c in PROFILE_FLAGS}}
                                     for d in dids])
    posts = pd.DataFrame({"did": pd.Series(dtype=object), "author_labels": pd.Series(dtype=object)})
    resolved = resolve_labels(collect_account_labels(status, prof, posts), cfg, NOW)
    stat = status_summary(status_timeline(status))
    return fuse_labels(pd.Index(dids), stat, label_summary(resolved, cfg), prof, cfg).set_index("did")


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)


def test_always_active_with_enough_checks_is_negative():
    y = run([account("a")]).loc["a"]
    assert y["n_valid_checks"] == 10 and y["valid_checks_source"] == "check_count_no_failures"
    assert y["label_state"] == "negative"
    assert y["y_strict"] == 0 and y["y_sustained"] == 0 and y["y_coord"] == 0 and y["y_broad"] == 0


def test_insufficient_history_is_unknown():
    few = account("few", last="2026-11-02T00:00:00Z", check_count=2)
    short = account("short", last="2026-11-01T20:00:00Z", check_count=5)
    y = run([few, short])
    assert y.loc["few", "label_state"] == "unknown_too_few_checks"
    assert y.loc["short", "label_state"] == "unknown_too_few_checks"
    assert y[["y_strict", "y_coord", "y_broad"]].isna().all().all()


def test_rewound_record_without_check_count_does_not_invent_checks():
    # a snapshot rewound to a cutoff clears check_count and may set last_checked_at to the cutoff
    y = run([account("r", check_count=None, last="2026-12-06T12:00:00Z")]).loc["r"]
    assert y["n_valid_checks"] == 1 and y["valid_checks_source"] == "observed_days"
    assert y["label_state"] == "unknown_too_few_checks" and is_nan(y["y_broad"])


def test_transitions_are_not_counted_as_checks():
    # a failed probe makes check_count include failures, so only observed successful days count
    doc = account("f", last="2026-11-03T00:00:00Z", check_count=20,
                  transitions=[change("ACTIVE", "RATE_LIMITED", "2026-11-02T00:00:00Z"),
                               change("RATE_LIMITED", "ACTIVE", "2026-11-03T00:00:00Z")])
    y = run([doc]).loc["f"]
    assert y["n_valid_checks"] == 2 and y["valid_checks_source"] == "observed_days"
    assert y["label_state"] == "unknown_too_few_checks"


def test_check_count_not_transition_count_when_no_failures():
    # label only changes add transitions while the account stays active, so the check count comes from check_count
    doc = account("l", check_count=10,
                  transitions=[change("ACTIVE", "ACTIVE", "2026-11-02T00:00:00Z", labels=["!no-unauthenticated"]),
                               change("ACTIVE", "ACTIVE", "2026-11-03T00:00:00Z")])
    y = run([doc]).loc["l"]
    assert y["observed_valid_check_days"] == 4 and y["n_valid_checks"] == 10
    assert y["label_state"] == "negative"


def test_takedown_from_transition_is_strict_with_its_time():
    doc = account("t", status="TAKEDOWN", check_count=8,
                  transitions=[change("ACTIVE", "TAKEDOWN", "2026-11-05T00:00:00Z", err="AccountTakedown")])
    y = run([doc]).loc["t"]
    assert y["label_state"] == "positive_strict"
    assert y["y_strict"] == 1 and y["y_coord"] == 1 and y["y_broad"] == 1
    assert y["label_first_ts"] == pd.Timestamp("2026-11-05T00:00:00Z")


def test_reversed_takedown_is_strict_but_not_sustained():
    kept = account("k", status="TAKEDOWN", check_count=8,
                   transitions=[change("ACTIVE", "TAKEDOWN", "2026-11-05T00:00:00Z", err="AccountTakedown")])
    back = account("r", check_count=8,
                   transitions=[change("ACTIVE", "TAKEDOWN", "2026-11-05T00:00:00Z", err="AccountTakedown"),
                                change("TAKEDOWN", "ACTIVE", "2026-11-08T00:00:00Z")])
    y = run([kept, back])
    assert y.loc["k", "y_strict"] == 1 and y.loc["k", "y_sustained"] == 1
    assert y.loc["r", "y_strict"] == 1 and is_nan(y.loc["r", "y_sustained"])


def test_deactivation_then_reactivation_is_unknown():
    doc = account("d", check_count=10,
                  transitions=[change("ACTIVE", "DEACTIVATED", "2026-11-03T00:00:00Z"),
                               change("DEACTIVATED", "ACTIVE", "2026-11-06T00:00:00Z")],
                  label_broad_inauthentic=False)
    y = run([doc]).loc["d"]
    assert y["reactivated"] and y["label_state"] == "unknown_reactivated"
    assert y[["y_strict", "y_coord", "y_broad"]].isna().all()


def test_ended_deactivated_is_broad_only():
    doc = account("g", status="DEACTIVATED", check_count=10, label_broad_inauthentic=True, label_churn=True,
                  transitions=[change("ACTIVE", "DEACTIVATED", "2026-11-04T00:00:00Z")])
    y = run([doc]).loc["g"]
    assert y["label_state"] == "positive_broad_only"
    assert y["y_broad"] == 1 and is_nan(y["y_coord"]) and is_nan(y["y_strict"])


def test_collector_broad_flag_alone_is_not_broad_positive():
    # the collector sets label_broad_inauthentic for the loosely matched SPAM_LABEL status
    doc = account("s", status="SPAM_LABEL", check_count=10, label_broad_inauthentic=True,
                  transitions=[change("ACTIVE", "SPAM_LABEL", "2026-11-04T00:00:00Z", labels=["spam-reply"])])
    y = run([doc]).loc["s"]
    assert y["label_state"] == "unknown_unverified_spam_label"
    assert y[["y_strict", "y_coord", "y_broad"]].isna().all()


def test_y_coord_needs_a_moderation_label():
    third = {"src": "did:plc:somecommunitylabeler", "val": "spam", "cts": "2026-11-02T00:00:00Z"}
    mod = {"src": BSKY_MOD_DID, "val": "spam", "cts": "2026-11-02T00:00:00Z"}
    profiles = [{"did": "p", "raw_labels": [third], "label_flag_spam": True,
                 "label_flag_takedown": False, "label_flag_suspend": False},
                {"did": "m", "raw_labels": [mod], "label_flag_spam": True,
                 "label_flag_takedown": False, "label_flag_suspend": False}]
    y = run([account("p"), account("m")], profiles)
    assert y.loc["p", "label_state"] == "negative" and y.loc["p", "y_coord"] == 0
    assert y.loc["m", "label_state"] == "positive_coord_label"
    assert y.loc["m", "y_coord"] == 1 and y.loc["m", "y_broad"] == 1 and is_nan(y.loc["m", "y_strict"])
    assert y.loc["m", "label_first_ts"] == pd.Timestamp("2026-11-02T00:00:00Z")


def test_older_one_document_per_check_format_still_works():
    docs = [{"did": "o", "handle": "o.test", "status": "ACTIVE", "status_code": 200, "error_name": None,
             "error_message": None, "raw_labels": [], "label_category": "ACTIVE_CLEAN",
             "checked_at": f"2026-11-0{day}T00:00:00Z", "check_date": None} for day in (1, 2, 3)]
    y = run(docs).loc["o"]
    assert y["n_valid_checks"] == 3 and y["valid_checks_source"] == "observed_days"
    assert y["label_state"] == "negative"


def test_rate_limited_without_code_is_a_failed_check():
    assert status_category("RATE_LIMITED", None, None, None) == "error"
    assert status_category("NETWORK_ERROR", None, "RequestException", None) == "error"


def test_loose_suspended_label_status_is_not_strict():
    # the collector sets SUSPENDED_LABEL and its strict flag when any labeler's label name contains suspend
    third = {"src": "did:plc:somecommunitylabeler", "val": "suspend-me", "cts": "2026-11-02T00:00:00Z"}
    doc = account("u", status="SUSPENDED_LABEL", check_count=10, label_strict_takedown=True,
                  transitions=[change("ACTIVE", "SUSPENDED_LABEL", "2026-11-04T00:00:00Z", labels=["suspend-me"])])
    profiles = [{"did": "u", "raw_labels": [third], "label_flag_spam": False,
                 "label_flag_takedown": False, "label_flag_suspend": False}]
    y = run([doc], profiles).loc["u"]
    assert is_nan(y["y_strict"]) or y["y_strict"] == 0
    assert y["ever_suspended"] == False  # noqa: E712
    assert status_category("SUSPENDED_LABEL", 200, None, None) == "other"


def test_bluesky_takedown_label_still_counts():
    mod = {"src": BSKY_MOD_DID, "val": "!takedown", "cts": "2026-11-02T00:00:00Z"}
    profiles = [{"did": "t", "raw_labels": [mod], "label_flag_spam": False,
                 "label_flag_takedown": False, "label_flag_suspend": False}]
    y = run([account("t")], profiles).loc["t"]
    assert y["y_strict"] == 1


def test_unspecced_takedown_from_bluesky_counts_and_the_loose_profile_flag_does_not():
    mod = {"src": BSKY_MOD_DID, "val": "!unspecced-takedown", "cts": "2026-11-02T00:00:00Z"}
    third = {"src": "did:plc:somecommunitylabeler", "val": "takedown-please", "cts": "2026-11-02T00:00:00Z"}
    profiles = [{"did": "v", "raw_labels": [mod], "label_flag_spam": False,
                 "label_flag_takedown": True, "label_flag_suspend": False},
                {"did": "w", "raw_labels": [third], "label_flag_spam": False,
                 "label_flag_takedown": True, "label_flag_suspend": False}]
    y = run([account("v"), account("w")], profiles)
    assert y.loc["v", "y_strict"] == 1
    assert y.loc["w", "y_strict"] != 1
