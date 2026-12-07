"""
Topic families of the collection queries. Every post was collected by a search query, and queries are
grouped into three families used for topic slices and for the significance test null.
F1 is crypto promotion, F2 wallet recovery, F3 giveaways and urgency.
"""

from __future__ import annotations

import pandas as pd

FAMILIES = {
    "F1": ["$ETH", "$SOL", "$XRP", "crypto", "binance", "coinbase", "dyor", "wagmi", "safu", "x gem",
           "white paper", "presale", "presale event", "presale whitelist", "whitelist", "airdrop", "airdrop free"],
    "F2": ["recover", "recovery", "wallet", "wallet recovery", "metamask", "metamask wallet", "yoroi",
           "drop address", "coinbase recover"],
    "F3": ["giveaway", "crypto giveaway", "binance giveaway", "Mr Beast", "mr. beast", "limited time",
           "limited time only", "urgent update", "telegram", "telegram gem", "t.me"],
}
TAG_FAMILY = {tag.lower(): fam for fam, tags in FAMILIES.items() for tag in tags}
OTHER = "other"


def family(tags: pd.Series) -> pd.Series:
    """
    Topic family of each query tag. Tags outside the three families, such as repost_graph, get other.

    :param tags: Series, query tags
    :returns: Series, F1, F2, F3, or other
    """
    return tags.str.lower().map(TAG_FAMILY).fillna(OTHER)
