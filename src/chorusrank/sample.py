"""
A small pseudonymised sample of the preprocessed data, small enough to commit, so the guided notebook can run
the real pipeline end to end in minutes on a fresh clone.

The sample keeps whole campaign groups, every group with a removed account, the largest groups and a random
set of other accounts, so near-duplicate clusters, co-activity links and removals survive. Before anything is
written, every account identifier and handle is replaced by a salted hash, and every word of every post is
replaced by a made-up word of the same length and capitalisation. The same word always becomes the same
made-up word within one sample, so copied posts stay copies, but no sentence can be read or searched for.
Links keep only domains that many accounts used, which are public sites, and the rest of each link is hashed.
Bios, display names, websites and the gold-set files are never copied. The salt is drawn at random and not
stored, so the hashes cannot be reversed.

    uv run python -m chorusrank.sample build      rebuild sample_data from the current snapshot and check it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from chorusrank import snapshot
from chorusrank.paths import snapshot_name, stage_dir

SAMPLE = snapshot.ROOT / "sample_data"

DID = re.compile(r"did:(?:plc|web):[A-Za-z0-9._:%-]+")
URL = re.compile(r"https?://[^\s\]\)\"'<>]+")
WORD = re.compile(r"[^\W\d_]+|\d+")
TABLES = ("accounts", "labels", "posts", "post_entities", "interactions")
DROP = {
    "accounts": ["profile_handle", "latest_handle", "display_name", "description"],
    "posts": ["facets", "previous_text"],
}
TEXT_COLUMNS = {"text", "norm_text", "display_text"}
URL_COLUMNS = {"urls"}
DOMAIN_COLUMNS = {"domains"}
TAG_COLUMNS = {"tags"}
HANDLE_COLUMNS = {"handle"}
HASH_COLUMNS = {"cid", "rkey", "content_hash", "prev_content_hash"}


class Scrubber:
    """
    Salted replacements for identifiers, words, links and tags, consistent within one sample.

    :param keep_domains: set of str, domains used by many accounts, kept as they are
    :param keep_tags: set of str, hashtags used by many accounts, kept as they are
    :param salt: str or None, secret mixed into every hash, random when None
    """

    def __init__(self, keep_domains: set, keep_tags: set, salt: str | None = None):
        self.keep_domains, self.keep_tags = keep_domains, keep_tags
        self.salt = salt or secrets.token_hex(16)

    def digest(self, text: str, n: int = 16) -> str:
        """
        Salted hash of a string.

        :param text: str, value to hide
        :param n: int, hex characters kept
        :returns: str, hash
        """
        return hashlib.sha256((self.salt + text).encode("utf-8")).hexdigest()[:n]

    def did(self, text: str) -> str:
        """
        Every account identifier inside a string replaced by a hashed one.

        :param text: str, value that may contain identifiers
        :returns: str, value with identifiers hashed
        """
        return DID.sub(lambda m: "did:plc:" + self.digest(m[0], 24), text)

    def word(self, w: str) -> str:
        """
        A made-up word of the same length and capitalisation, or digits of the same length.

        :param w: str, word or run of digits
        :returns: str, replacement
        """
        h = self.digest(w.lower(), 64)
        if w.isdigit():
            return "".join(str(int(c, 16) % 10) for c in (h * 4)[:len(w)])
        letters = [chr(ord("a") + int(c, 16) % 26) for c in (h * 4)[:len(w)]]
        return "".join(l.upper() if o.isupper() else l for l, o in zip(letters, w))

    def domain(self, d: str) -> str:
        """
        A domain kept when many accounts used it, otherwise a hashed placeholder.

        :param d: str, domain
        :returns: str, kept or hashed domain
        """
        d = str(d).lower()
        return d if d in self.keep_domains else f"d{self.digest(d, 10)}.example"

    def url(self, u: str) -> str:
        """
        A link reduced to its kept or hashed domain and a hashed path.

        :param u: str, link
        :returns: str, safe link
        """
        host = re.sub(r"^https?://", "", u).split("/")[0].split("?")[0].removeprefix("www.")
        return f"https://{self.domain(host)}/{self.digest(u, 10)}"

    def text(self, t: str) -> str:
        """
        Post text with links and identifiers replaced first and every word then made up.

        :param t: str, text
        :returns: str, unreadable text with the same shape
        """
        t = URL.sub(lambda m: self.url(m[0]), t)
        t = self.did(t)
        parts = re.split(r"(https://\S+|did:plc:[0-9a-f]+)", t)
        return "".join(p if re.match(r"https://|did:plc:", p) else WORD.sub(lambda m: self.word(m[0]), p)
                       for p in parts)

    def handle(self, h: str) -> str:
        """
        A handle with its name made up, keeping .bsky.social so the default-domain features stay right.

        :param h: str, handle
        :returns: str, made-up handle of the same shape
        """
        h = str(h)
        if h.endswith(".bsky.social"):
            return self.text(h.removesuffix(".bsky.social")) + ".bsky.social"
        return ".".join(self.text(part) for part in h.split("."))

    def tag(self, t: str) -> str:
        """
        A hashtag kept when many accounts used it, otherwise made up.

        :param t: str, hashtag
        :returns: str, kept or made-up hashtag
        """
        return t if str(t).lower() in self.keep_tags else self.text(str(t))

    def value(self, v, how):
        """
        Apply one replacement to a value, a list of values, or nothing.

        :param v: object, cell value
        :param how: callable, replacement for one string
        :returns: object, replaced value of the same kind
        """
        if isinstance(v, str):
            return how(v)
        if isinstance(v, (list, tuple, np.ndarray)):
            return np.array([how(x) if isinstance(x, str) else x for x in v], dtype=object)
        return v

    def table(self, name: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Every text column of a table made safe.

        :param name: str, table name
        :param df: DataFrame, table
        :returns: DataFrame, safe copy
        """
        df = df.drop(columns=[c for c in DROP.get(name, []) if c in df.columns]).copy()
        if "website" in df.columns:
            df["website"] = df["website"].map(lambda w: "listed" if isinstance(w, str) and w else None)
        for col in df.columns:
            if df[col].dtype != object:
                continue
            if col in TEXT_COLUMNS:
                how = self.text
            elif col in URL_COLUMNS:
                how = self.url
            elif col in DOMAIN_COLUMNS:
                how = self.domain
            elif col in TAG_COLUMNS:
                how = self.tag
            elif col in HANDLE_COLUMNS:
                how = self.handle
            elif col in HASH_COLUMNS:
                how = self.digest
            else:
                how = self.did
            df[col] = df[col].map(lambda v, how=how: self.value(v, how))
        if name == "post_entities":
            kinds = {"url": self.url, "domain": self.domain, "hashtag": self.tag, "mention": self.did}
            df["value"] = [kinds.get(k, lambda x: x)(v) if isinstance(v, str) else v
                           for k, v in zip(df["entity_type"], df["value"])]
            df.loc[df["entity_type"].eq("mention") & ~df["value"].astype(str).str.startswith("did:"), "value"] = (
                df["value"].astype(str).map(self.handle))
        return df


def choose_accounts(features: pd.DataFrame, largest: int = 15, others: int = 2000, seed: int = 881) -> pd.Index:
    """
    Accounts in the sample: every campaign group with a removed account, the largest groups, and a random set
    of the remaining accounts.

    :param features: DataFrame, feature table with group and y_strict
    :param largest: int, number of largest groups always kept
    :param others: int, random accounts added from the rest
    :param seed: int, random seed
    :returns: Index, chosen account identifiers
    """
    sizes = features["group"].value_counts()
    removed_groups = set(features.loc[features["y_strict"].eq(1), "group"])
    keep = removed_groups | set(sizes.index[:largest])
    chosen = features.index[features["group"].isin(keep)]
    rest = features.index.difference(chosen)
    extra = pd.Index(np.random.default_rng(seed).choice(rest, min(others, len(rest)), replace=False))
    return chosen.union(extra)


def popular(values: pd.Series, owners: pd.Series, at_least: int = 20) -> set:
    """
    Values used by at least a given number of distinct accounts.

    :param values: Series, one value per row
    :param owners: Series, account of each row
    :param at_least: int, distinct accounts needed
    :returns: set of str, lower-cased popular values
    """
    counts = pd.DataFrame({"v": values.astype(str).str.lower(), "o": owners}).drop_duplicates().groupby("v").size()
    return set(counts.index[counts >= at_least])


def make_sample(out: Path, snap: str, largest: int = 15, others: int = 2000) -> dict:
    """
    Write the pseudonymised sample under out/processed/clean/<snapshot>/ and a stub snapshot manifest.

    :param out: Path, sample root folder
    :param snap: str, snapshot date
    :param largest: int, largest campaign groups always kept
    :param others: int, random extra accounts
    :returns: dict, rows written per table
    """
    pp = stage_dir("clean", snap)
    features = pd.read_parquet(stage_dir("features", snap) / "features.parquet")
    dids = set(choose_accounts(features, largest, others))
    entities = pd.read_parquet(pp / "post_entities.parquet")
    domains = popular(entities.loc[entities["entity_type"].eq("domain"), "value"],
                      entities.loc[entities["entity_type"].eq("domain"), "did"])
    tags = popular(entities.loc[entities["entity_type"].eq("hashtag"), "value"],
                   entities.loc[entities["entity_type"].eq("hashtag"), "did"])
    # a popular domain that is also someone's handle is hashed too
    handles = set(pd.read_parquet(pp / "accounts.parquet", columns=["handle"])["handle"].dropna().str.lower())
    scrub = Scrubber(domains - handles, tags - handles)
    target = out / "processed" / "clean" / snap
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in TABLES:
        df = entities if name == "post_entities" else pd.read_parquet(pp / f"{name}.parquet")
        col = "src_did" if name == "interactions" else "did"
        df = df[df[col].isin(dids)]
        safe = scrub.table(name, df)
        safe.to_parquet(target / f"{name}.parquet", index=False)
        counts[name] = len(safe)
    manifest = out / "snapshot" / snap
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "manifest.json").write_text(json.dumps({"snapshot": snap, "sample": True, "rows": counts}, indent=2))
    return counts


def leaks(out: Path, snap: str) -> dict:
    """
    Search the written sample for anything from the original data that should have been replaced. Account
    identifiers are searched everywhere. Handles are searched as whole tokens everywhere except inside links to
    kept popular domains, since some organisations use their public domain as their handle. Words of seven or
    more letters from the original posts are searched in the post text columns, after removing kept popular
    domains and hashtags.

    :param out: Path, sample root folder
    :param snap: str, snapshot date
    :returns: dict, number of hits per kind, all zero when the sample is safe
    """
    pp = stage_dir("clean", snap)
    accounts = pd.read_parquet(pp / "accounts.parquet")
    posts = pd.read_parquet(pp / "posts.parquet")
    texts, everything = [], []
    for name in TABLES:
        df = pd.read_parquet(out / "processed" / "clean" / snap / f"{name}.parquet")
        for col in df.columns[df.dtypes == object]:
            values = []
            for v in df[col].dropna():
                if isinstance(v, str):
                    values.append(v)
                elif isinstance(v, (list, np.ndarray)):
                    values.extend(str(x) for x in v)
            everything.extend(values)
            if col in TEXT_COLUMNS:
                texts.extend(values)
    blob = "\n".join(everything)
    tokens = set(re.split(r"[\s/@]+", URL.sub(" ", blob)))
    dids = set(accounts["did"])
    handles = {h for h in accounts["handle"].dropna() if len(h) > 6}
    words = set()
    for t in posts["text"].dropna().sample(3000, random_state=881):
        words |= {w.lower() for w in re.findall(r"[A-Za-z]{7,}", URL.sub(" ", t))}
    sample_words = {w.lower() for w in re.findall(r"[A-Za-z]{7,}", URL.sub(" ", "\n".join(texts)))}
    return {"account_ids": len(set(DID.findall(blob)) & dids), "handles": len(tokens & handles),
            "post_words_of_7_letters_or_more": len(words & sample_words)}


RESULT_FILES = {
    "label_counts": None,
    "similarity": ("similarity", None, "report.json"),
    "graph": ("graph", None, "report.json"),
    "significance": ("significance", None, "report.json"),
    "features": ("features", None, "report.json"),
    "after_label": ("features", None, "after_label.json"),
    "models": ("models", "y_strict", "report.json"),
    "models_y_sustained": ("models", "y_sustained", "report.json"),
    "models_y_coord": ("models", "y_coord", "report.json"),
    "models_y_broad": ("models", "y_broad", "report.json"),
    "models_y_strict_known_only": ("models", "y_strict_known_only", "report.json"),
    "field_standard": ("field_standard", None, "report.json"),
    "propagation": ("models", "y_strict", "propagation.json"),
    "prospective": ("models", "y_strict", "prospective.json"),
    "errors": ("models", "y_strict", "errors.json"),
    "insights": ("models", "y_strict", "insights.json"),
    "comparisons": ("comparisons", None, "report.json"),
    "gold": ("gold", None, "report.json"),
    "gold_evaluation": ("gold", None, "evaluation.json"),
    "gold_pairs": ("gold", None, "pairs.json"),
    "gold_pair_communities": ("gold", None, "pair_communities.json"),
    "gold_links": ("gold", None, "links.json"),
    "extension": ("extension", None, "extension_platt.json"),
    "final": ("extension", None, "final_platt.json"),
    "dynamic": ("dynamic", None, "report.json"),
    "dynamic_compare": ("dynamic", None, "compare.json"),
    "dynamic_gold": ("dynamic", None, "gold.json"),
    "dynamic_activity": ("dynamic", None, "activity.json"),
    "dynamic_text_5_minutes_activity": ("dynamic", "text_5_minutes", "activity.json"),
    "dynamic_text_same_day_activity": ("dynamic", "text_same_day", "activity.json"),
    "dynamic_text_5_minutes": ("dynamic", "text_5_minutes", "report.json"),
    "dynamic_text_5_minutes_compare": ("dynamic", "text_5_minutes", "compare.json"),
    "dynamic_text_5_minutes_gold": ("dynamic", "text_5_minutes", "gold.json"),
    "dynamic_text_same_day": ("dynamic", "text_same_day", "report.json"),
    "dynamic_text_same_day_compare": ("dynamic", "text_same_day", "compare.json"),
    "dynamic_text_same_day_gold": ("dynamic", "text_same_day", "gold.json"),
    "clustering": ("clustering", None, "report.json"),
    "clustering_gold": ("clustering", None, "gold.json"),
    "nongold": ("nongold", None, "report.json"),
    "nongold_evaluation": ("nongold", None, "evaluation.json"),
}


def save_results(dest: Path, snap: str) -> list:
    """
    Copy the summary results of the full run, which hold counts and measures but no account, to a folder
    that is committed, and refuse any file that contains an account identifier or a link to a post.

    :param dest: Path, folder for the summaries
    :param snap: str, snapshot date
    :returns: list of str, files written
    """
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for name, where in RESULT_FILES.items():
        if where is None:
            labels = pd.read_parquet(stage_dir("clean", snap) / "labels.parquet")
            text = json.dumps({y: {"positive": int(labels[y].eq(1).sum()), "negative": int(labels[y].eq(0).sum()),
                                   "unknown": int(labels[y].isna().sum())}
                               for y in ("y_strict", "y_sustained", "y_coord", "y_broad")}, indent=2)
        else:
            stage, run, file = where
            path = stage_dir(stage, snap, run) / file
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
        if DID.search(text) or "at://" in text:
            raise ValueError(f"{name} holds an account identifier and was not copied")
        (dest / f"{name}.json").write_text(text, encoding="utf-8")
        written.append(f"{name}.json")
    return written


def build(out: Path, snap: str) -> dict:
    """
    Write a new sample into a temporary folder, search it for leaks, and move it into out only when every leak
    count is zero, so a sample with a leak is never left in the repository.

    :param out: Path, sample root folder
    :param snap: str, snapshot date
    :returns: dict, rows written per table and leak counts
    """
    if snapshot.DATA.resolve() == out.resolve():
        raise SystemExit("CHORUSRANK_DATA points at the sample, unset it so the sample is drawn from the full data")
    tmp = Path(tempfile.mkdtemp(prefix="sample_", dir=out.parent))
    try:
        rows = make_sample(tmp, snap)
        found = leaks(tmp, snap)
        if any(found.values()):
            raise SystemExit(f"the new sample leaks {found}, so it was not written")
        for part in (Path("processed") / "clean" / snap, Path("snapshot") / snap):
            shutil.rmtree(out / part, ignore_errors=True)
            (out / part).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp / part), str(out / part))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    accounts = rows["accounts"]
    print(f"{accounts:,} accounts written to {out}, leaks {found}")
    return {"rows": rows, "leaks": found}


def main():
    """Run the chosen command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "results"])
    ap.add_argument("--snapshot", default=None, help="snapshot date, latest when omitted")
    args = ap.parse_args()
    if args.command == "results":
        written = save_results(snapshot.ROOT / "results", snapshot_name(args.snapshot))
        print(f"{len(written)} summaries written to results")
    else:
        build(SAMPLE, snapshot_name(args.snapshot))


if __name__ == "__main__":
    main()
