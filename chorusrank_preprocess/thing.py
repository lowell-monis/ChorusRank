import pandas as pd
a = pd.read_parquet("data/processed/accounts.parquet")
prof = a[a["has_profile"]]

def nonempty(v):
    return v is not None and len(v) > 0

print("Bluesky moderation labels:", prof["mod_labels"].map(nonempty).sum())
print("third-party labeler labels:", prof["third_party_labels"].map(nonempty).sum())
print("either (excl. self-labels):", (prof["mod_labels"].map(nonempty) | prof["third_party_labels"].map(nonempty)).sum())