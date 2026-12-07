"""
Write a readable validation report, report.md, and the raw numbers, stats.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _vc(s: pd.Series, n: int = 20) -> dict:
    """
    Top value counts including missing values.

    :param s: Series, values
    :param n: int, number of values kept
    :returns: dict of str to int, value to count
    """
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).head(n).items()}


def _table(d: dict, h1: str = "value", h2: str = "count") -> str:
    """
    Two-column markdown table.

    :param d: dict, rows as key to value
    :param h1: str, first header
    :param h2: str, second header
    :returns: str, markdown table
    """
    lines = [f"| {h1} | {h2} |", "|---|---:|"]
    lines += [f"| {k} | {v:,} |" if isinstance(v, int) else f"| {k} | {v} |" for k, v in d.items()]
    return "\n".join(lines)


def _label_counts(acc: pd.DataFrame) -> dict:
    """
    Positive, negative, and unknown counts for each target.

    :param acc: DataFrame, accounts with y_strict, y_coord, y_broad
    :returns: dict, counts per target
    """
    out = {}
    for y in ("y_strict", "y_coord", "y_broad"):
        out[y] = {"positive": int((acc[y] == 1).sum()), "negative": int((acc[y] == 0).sum()),
                  "unknown": int(acc[y].isna().sum())}
    return out


def write_report(out: Path, t: dict[str, pd.DataFrame], stats: dict) -> None:
    """
    Write stats.json and report.md for one run.

    :param out: Path, output folder
    :param t: dict of str to DataFrame, output tables
    :param stats: dict, statistics collected during the run, extended in place
    """
    posts, acc, groups = t["posts"], t["accounts"], t["content_groups"]
    ent, inter = t["post_entities"], t["interactions"]
    authors = acc.loc[acc["has_posts"]]

    s = stats
    s["posts"] = {
        "rows": int(len(posts)), "posts": int(posts["is_post"].sum()),
        "reposts": int(posts["is_repost"].sum()), "replies": int(posts["is_reply"].sum()),
        "quotes": int(posts["is_quote"].sum()), "edited": int(posts["is_edited"].sum()),
        "bridged": int(posts["is_bridged"].sum()),
        "backdated": int(posts["is_backdated"].sum()),
        "future_dated": int(posts["is_future_dated"].sum()),
        "facet_offset_errors": int(posts["facet_errors"].sum()),
        "similarity_eligible": int(posts["similarity_eligible"].sum()),
        "text_status": _vc(posts["text_status"]), "ts_source": _vc(posts["ts_source"]),
        "date_min": str(posts["ts"].min()), "date_max": str(posts["ts"].max()),
    }
    s["content_groups"] = {
        "distinct_hashes": int(len(groups)),
        "cross_account_groups": int(groups["cross_account"].sum()),
        "posts_in_cross_account_groups": int(groups.loc[groups["cross_account"], "n_posts"].sum()),
    }
    s["entities"] = _vc(ent["entity_type"])
    s["top_domains"] = _vc(ent.loc[ent["entity_type"] == "domain", "value"], 15)
    s["interactions"] = _vc(inter["type"])
    s["coverage"] = {
        "accounts_total": int(len(acc)), "authors": int(len(authors)),
        "authors_with_profile": int(authors["has_profile"].sum()),
        "authors_with_status_checks": int(authors["has_status_checks"].sum()),
        "profiles_without_posts": int((acc["has_profile"] & ~acc["has_posts"]).sum()),
    }
    s["label_state_all_accounts"] = _vc(acc["label_state"])
    s["labels_authors"] = _label_counts(authors)
    ev = authors["label_evidence"].explode().dropna()
    s["label_evidence_authors"] = _vc(ev)

    per_slice = {}
    sl = authors[["did", "time_slices_active", "y_coord", "y_strict"]].explode("time_slices_active")
    for name, g in sl.groupby("time_slices_active"):
        per_slice[str(name)] = {
            "posts": int((posts["time_slice"] == name).sum()), "accounts": int(len(g)),
            "y_coord_pos": int((g["y_coord"] == 1).sum()), "y_coord_neg": int((g["y_coord"] == 0).sum()),
            "y_strict_pos": int((g["y_strict"] == 1).sum()),
        }
    s["per_time_slice"] = per_slice
    per_topic = {}
    for name, g in authors.groupby("primary_query_tag"):
        per_topic[str(name)] = {"accounts": int(len(g)),
                                "y_coord_pos": int((g["y_coord"] == 1).sum()),
                                "y_coord_neg": int((g["y_coord"] == 0).sum())}
    s["per_topic"] = dict(sorted(per_topic.items(), key=lambda kv: -kv[1]["accounts"])[:25])

    (out / "stats.json").write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")

    md = ["# Preprocessing report", ""]
    md += ["## Records", _table(s["dedup"]), ""]
    p = {k: v for k, v in s["posts"].items() if not isinstance(v, dict)}
    md += ["## Posts", _table(p), "", "Text status:", _table(s["posts"]["text_status"]),
           "", "Timestamp source:", _table(s["posts"]["ts_source"]), ""]
    md += ["## Duplicate text (exact, after normalization)", _table(s["content_groups"]), ""]
    top = groups.loc[groups["cross_account"]].head(10)
    if len(top):
        md += ["| accounts | posts | span (min) | example |", "|---:|---:|---:|---|"]
        for r in top.itertuples():
            ex = str(r.example_text)[:80].replace("|", "/").replace("\n", " ")
            md.append(f"| {r.n_accounts} | {r.n_posts} | {r.span_s / 60:,.1f} | {ex} |")
        md.append("")
    md += ["## Entities", _table(s["entities"]), "", "Top domains:", _table(s["top_domains"]), ""]
    md += ["## Interactions", _table(s["interactions"]), ""]
    md += ["## Coverage", _table(s["coverage"]), ""]
    md += ["## Labels", "Label state, all accounts:", _table(s["label_state_all_accounts"]), "",
           "Targets, authors only:", "| target | positive | negative | unknown |", "|---|---:|---:|---:|"]
    md += [f"| {k} | {v['positive']:,} | {v['negative']:,} | {v['unknown']:,} |"
           for k, v in s["labels_authors"].items()]
    md += ["", "Positive evidence, authors:", _table(s["label_evidence_authors"]), ""]
    md += ["## Time slices", "| slice | start | end | posts | accounts | y_coord + | y_coord − | y_strict + |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    bounds = {b["slice"]: b for b in s["time_slices"]}
    for k, v in per_slice.items():
        b = bounds.get(k, {})
        md.append(f"| {k} | {b.get('start', '')[:16]} | {b.get('end', '')[:16]} | {v['posts']:,} | "
                  f"{v['accounts']:,} | {v['y_coord_pos']:,} | {v['y_coord_neg']:,} | {v['y_strict_pos']:,} |")
    md += ["", "## Topic slices (primary query tag, top 25)",
           "| query tag | accounts | y_coord + | y_coord − |", "|---|---:|---:|---:|"]
    md += [f"| {k} | {v['accounts']:,} | {v['y_coord_pos']:,} | {v['y_coord_neg']:,} |"
           for k, v in s["per_topic"].items()]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
