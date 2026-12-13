import numpy as np
import pandas as pd

from chorusrank.sample import Scrubber, choose_accounts


def scrubber():
    return Scrubber(keep_domains={"t.me"}, keep_tags={"crypto"}, salt="test")


def test_identifiers_and_handles_are_replaced_consistently():
    s = scrubber()
    did = "did:plc:abcdefghijklmnopqrstuvwx"
    assert did not in s.did(f"at://{did}/app.bsky.feed.post/1")
    assert s.did(did) == s.did(did)
    assert s.handle("alice99.bsky.social").endswith(".bsky.social")
    assert "alice" not in s.handle("alice99.bsky.social")
    assert len(s.handle("alice99.bsky.social")) == len("alice99.bsky.social")


def test_text_keeps_shape_but_not_words():
    s = scrubber()
    original = "Claim your FREE Bitcoin now at https://scam.example.org/x?ref=bob 2024"
    out = s.text(original)
    assert "Bitcoin" not in out and "bob" not in out and "scam" not in out
    assert out.split()[2].isupper()
    assert s.text(original) == out
    assert s.text("Claim your FREE Ether") .split()[:3] == out.split()[:3]


def test_links_keep_only_popular_domains():
    s = scrubber()
    assert s.url("https://t.me/somegroup").startswith("https://t.me/")
    assert "private" not in s.url("https://private-site.net/page")
    assert s.domain("private-site.net").endswith(".example")


def test_tables_drop_profile_text_and_hash_entities():
    s = scrubber()
    accounts = pd.DataFrame({"did": ["did:plc:aaaaaaaaaaaaaaaaaaaaaaaa"], "handle": ["bob.bsky.social"],
                             "display_name": ["Bob"], "description": ["my bio"], "website": ["https://bob.me"]})
    out = s.table("accounts", accounts)
    assert "display_name" not in out and "description" not in out
    assert out["website"].iloc[0] == "listed"
    entities = pd.DataFrame({"entity_type": ["url", "hashtag", "hashtag", "mention"],
                             "value": ["https://bob.me/x", "crypto", "bobsclub", "did:plc:aaaaaaaaaaaaaaaaaaaaaaaa"],
                             "did": ["did:plc:aaaaaaaaaaaaaaaaaaaaaaaa"] * 4})
    out = s.table("post_entities", entities)
    assert out["value"].iloc[1] == "crypto"
    assert "bob" not in " ".join(out["value"])


def test_sample_keeps_whole_groups_with_removals():
    features = pd.DataFrame({"group": ["a", "a", "b", "c", "d"], "y_strict": [0, 1, 0, 0, 0]},
                            index=[f"u{i}" for i in range(5)])
    chosen = choose_accounts(features, largest=0, others=1)
    assert {"u0", "u1"} <= set(chosen)
    assert len(chosen) == 3
