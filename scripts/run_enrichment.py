"""Command line entry that adds profiles to accounts that have none."""

from __future__ import annotations

import argparse
from chorusrank.collection.enricher import ProfileEnricher
from chorusrank.storage import get_storage


def main() -> None:
    """Run the profile enricher over all accounts without a profile."""
    parser = argparse.ArgumentParser(description="Enrich collected DIDs with profile metadata")
    parser.add_argument("--limit", type=int, default=None, help="Max accounts to enrich (default: all pending)")
    args = parser.parse_args()

    storage = get_storage()
    enricher = ProfileEnricher(storage=storage)
    enricher.enrich_unprofiled_accounts(max_accounts=args.limit)


if __name__ == "__main__":
    main()
