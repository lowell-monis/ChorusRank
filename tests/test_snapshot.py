"""
Checks that cutting an export at an earlier time rewinds status records and drops later posts.
"""

import pandas as pd

from chorusrank.snapshot import as_of, status_as_of

CUTOFF = pd.Timestamp("2026-12-06T12:00:00Z")


def change(start, end, ts, labels=()):
    return {"from_status": start, "to_status": end, "from_category": start, "to_category": end,
            "timestamp": ts, "labels": list(labels), "error_name": None}


def test_status_rewound_to_cutoff():
    doc = {"did": "a", "first_checked_at": "2026-10-30T00:00:00Z", "last_checked_at": "2026-12-07T00:00:00Z",
           "status": "TAKEDOWN", "label_category": "TAKEDOWN", "initial_status": "ACTIVE", "raw_labels": [],
           "transitions": [change("ACTIVE", "DEACTIVATED", "2026-11-01T00:00:00Z"),
                           change("DEACTIVATED", "ACTIVE", "2026-11-02T00:00:00Z"),
                           change("ACTIVE", "TAKEDOWN", "2026-12-06T18:00:00Z")]}
    doc["check_count"] = 39
    out = status_as_of(doc, CUTOFF)
    assert out["status"] == "ACTIVE" and len(out["transitions"]) == 2
    assert out["check_count"] == 38 and out["check_count_estimated"]
    assert not out["ever_strict_takedown"] and out["ever_churn"] and out["is_currently_active"]
    assert out["last_checked_at"] == CUTOFF.isoformat()


def test_unchanged_status_kept():
    doc = {"did": "b", "first_checked_at": "2026-10-30T00:00:00Z", "last_checked_at": "2026-12-01T00:00:00Z",
           "status": "TAKEDOWN", "label_category": "TAKEDOWN", "initial_status": "ACTIVE", "raw_labels": [],
           "transitions": [change("ACTIVE", "TAKEDOWN", "2026-11-05T00:00:00Z")]}
    doc["check_count"] = 33
    out = status_as_of(doc, CUTOFF)
    assert out["status"] == "TAKEDOWN" and out["ever_strict_takedown"]
    assert out["check_count"] == 33 and not out["check_count_estimated"]
    assert out["last_checked_at"] == "2026-12-01T00:00:00Z"


def test_later_posts_and_their_accounts_dropped():
    docs = {"events": [{"did": "a", "collected_at": "2026-10-30T00:00:00Z"},
                       {"did": "c", "collected_at": "2026-12-07T00:00:00Z"}],
            "profiles": [{"did": "a"}, {"did": "c"}],
            "status_history": [{"did": "a", "first_checked_at": "2026-10-30T00:00:00Z", "status": "ACTIVE",
                                "initial_status": "ACTIVE", "transitions": []},
                               {"did": "c", "first_checked_at": "2026-12-07T00:00:00Z", "status": "ACTIVE",
                                "initial_status": "ACTIVE", "transitions": []}]}
    out = as_of(docs, CUTOFF)
    assert [d["did"] for d in out["events"]] == ["a"]
    assert [d["did"] for d in out["profiles"]] == ["a"] and [d["did"] for d in out["status_history"]] == ["a"]
