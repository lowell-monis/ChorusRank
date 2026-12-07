"""
Ground truth from moderation labels and daily status checks.

Labels are sparse and one-sided. An account never taken down is not proof of a genuine account, it may not
have been caught yet. So each target has three states. 1 means positive evidence such as a takedown, a
suspension, or a moderation label. 0 means checked often enough over enough days, always active, and never
labeled by a moderation service. NaN means unknown, for example too few checks or ambiguous outcomes.
Train and evaluate on the 0 and 1 rows, and keep the NaN rows for unsupervised baselines.

Known issue for the label owner. status_timeline expects one document per check with checked_at and
check_date, but status_history now stores one document per account with a transitions array, so the
negative rule cannot be met until the timeline is rebuilt from transitions.
"""

from __future__ import annotations

import pandas as pd

from .config import Config
from .util import flag, to_utc

STATUS_ORDER = ["active", "deactivated", "not_found", "suspended", "takendown", "error", "other"]


def status_category(status, code, err_name, err_msg) -> str:
    """
    Normalized status category of one status check.

    :param status: str or None, stored status
    :param code: int or None, HTTP status code
    :param err_name: str or None, API error name
    :param err_msg: str or None, API error message
    :returns: str, one of STATUS_ORDER
    """
    s = str(status or "").upper()
    e = str(err_name or "")
    m = str(err_msg or "").lower()
    if "TAKEN" in s or "TAKEDOWN" in s or e == "AccountTakedown":
        return "takendown"
    if "SUSPEND" in s or "suspend" in e.lower():
        return "suspended"
    if s == "DEACTIVATED" or e == "AccountDeactivated":
        return "deactivated"
    if "NOT_FOUND" in s or "NOTFOUND" in s or "DELETED" in s or "not found" in m:
        return "not_found"
    if s == "ACTIVE":
        return "active"
    if "ERROR" in s or (isinstance(code, (int, float)) and (code == 429 or code >= 500)):
        return "error"
    return "other"


def collect_account_labels(status: pd.DataFrame, profiles: pd.DataFrame,
                           posts: pd.DataFrame) -> pd.DataFrame:
    """
    Every account-level label seen in status checks, profiles, and post author fields, one row per sighting.
    Column names follow the Bluesky label format. src is the labeler that applied the label, val the label
    value such as spam, cts its creation time, neg whether it removes an earlier label, and exp its expiry.

    :param status: DataFrame, status checks with raw_labels
    :param profiles: DataFrame, profiles with raw_labels
    :param posts: DataFrame, posts with author_labels
    :returns: DataFrame, did, src, val, uri, cts, neg, exp, seen_in, cts_ts, exp_ts
    """
    rows = []

    def add(did, labels, source):
        if labels is None:
            return
        try:
            items = list(labels)
        except TypeError:
            return
        for lab in items:
            if isinstance(lab, dict) and lab.get("val"):
                rows.append({
                    "did": did, "src": lab.get("src"), "val": lab.get("val"),
                    "uri": lab.get("uri"), "cts": lab.get("cts"),
                    "neg": bool(lab.get("neg", False)), "exp": lab.get("exp"),
                    "seen_in": source,
                })

    for did, labs in zip(status["did"], status["raw_labels"]):
        add(did, labs, "status_history")
    for did, labs in zip(profiles["did"], profiles["raw_labels"]):
        add(did, labs, "profiles")
    for did, labs in zip(posts["did"], posts["author_labels"]):
        add(did, labs, "events_author")
    df = pd.DataFrame(rows, columns=["did", "src", "val", "uri", "cts", "neg", "exp", "seen_in"])
    df["cts_ts"] = to_utc(df["cts"])
    df["exp_ts"] = to_utc(df["exp"])
    return df


def resolve_labels(raw: pd.DataFrame, cfg: Config, now: pd.Timestamp) -> pd.DataFrame:
    """
    Apply negations and expiry and classify each label's source. Self labels such as !no-unauthenticated are
    account preferences, never moderation evidence. A later negating label from the same source cancels the
    label, and expired labels are inactive.

    :param raw: DataFrame, label sightings
    :param cfg: Config, labeler settings
    :param now: Timestamp, reference time for expiry, the snapshot time
    :returns: DataFrame, latest state per account, source, and value, with active and source_kind
    """
    if raw.empty:
        return raw.assign(active=pd.Series(dtype=bool), source_kind=pd.Series(dtype=object))
    r = raw.drop_duplicates(["did", "src", "val", "cts", "neg"]).copy()
    r = r.sort_values(["did", "src", "val", "cts_ts"], na_position="first", kind="stable")
    last = r.groupby(["did", "src", "val"], as_index=False).tail(1).copy()
    first_seen = r.loc[~r["neg"]].groupby(["did", "src", "val"])["cts_ts"].min()
    last["first_cts"] = [first_seen.get((d, s, v)) for d, s, v in
                         zip(last["did"], last["src"], last["val"])]
    exp = pd.to_datetime(last["exp_ts"], utc=True, errors="coerce")
    expired = exp.notna() & (exp < now)
    last["active"] = ~last["neg"] & ~expired
    last["source_kind"] = "third_party"
    last.loc[last["src"] == last["did"], "source_kind"] = "self"
    last.loc[last["src"].isin(cfg.mod_labeler_dids), "source_kind"] = "moderation"
    return last.drop(columns=["neg", "cts"]).reset_index(drop=True)


def label_summary(resolved: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Per-account label columns from resolved labels.

    :param resolved: DataFrame, resolved labels
    :param cfg: Config, label value sets
    :returns: DataFrame, label lists and has_ flags indexed by did
    """
    act = resolved.loc[resolved["active"]]
    mod = act.loc[act["source_kind"] == "moderation"]
    strict = mod.loc[mod["val"].isin(cfg.strict_label_values)]
    coord = mod.loc[mod["val"].isin(cfg.coordination_label_values)]
    neg_vals = cfg.strict_label_values | cfg.coordination_label_values | cfg.other_negative_mod_values
    any_neg = mod.loc[mod["val"].isin(neg_vals)]

    def vals(df):
        return df.groupby("did")["val"].agg(lambda s: sorted(set(s)))

    out = pd.DataFrame(index=pd.Index(sorted(resolved["did"].unique()), name="did"))
    out["mod_labels"] = vals(mod)
    out["third_party_labels"] = vals(act.loc[act["source_kind"] == "third_party"])
    out["self_labels"] = vals(act.loc[act["source_kind"] == "self"])
    out["has_strict_mod_label"] = out.index.isin(strict["did"])
    out["has_coord_mod_label"] = out.index.isin(coord["did"])
    out["has_any_negative_mod_label"] = out.index.isin(any_neg["did"])
    out["first_mod_label_ts"] = any_neg.groupby("did")["first_cts"].min()
    return out


def status_timeline(status: pd.DataFrame) -> pd.DataFrame:
    """
    One row per account and check day, the latest check that day, with a normalized status category.

    :param status: DataFrame, status checks
    :returns: DataFrame, timeline rows
    """
    s = status.copy()
    s["checked_ts"] = to_utc(s["checked_at"])
    s["status_cat"] = [
        status_category(a, b, c, d) for a, b, c, d in
        zip(s["status"], s["status_code"], s["error_name"], s["error_message"])
    ]
    s["check_date"] = s["check_date"].fillna(s["checked_ts"].dt.strftime("%Y-%m-%d"))
    s = (s.sort_values("checked_ts", kind="stable")
          .drop_duplicates(["did", "check_date"], keep="last"))
    keep = ["did", "handle", "check_date", "checked_ts", "status", "status_code",
            "error_name", "status_cat", "label_strict_takedown", "label_broad_inauthentic",
            "label_churn", "label_category", "is_self_declared_bot", "is_bot_labeled"]
    return s[keep].reset_index(drop=True)


def came_back(statuses: pd.Series) -> bool:
    """
    Whether an account deactivated and later became active again, which is usually a normal user.

    :param statuses: Series, status categories in time order
    :returns: bool, True when a deactivation is followed by an active check
    """
    seq = list(statuses)
    return any(s == "deactivated" and "active" in seq[i + 1:] for i, s in enumerate(seq))


def status_summary(tl: pd.DataFrame) -> pd.DataFrame:
    """
    Per-account summary of the status timeline, counting failed checks as missing.

    :param tl: DataFrame, status timeline
    :returns: DataFrame, check counts, spans, ever_ flags, first_ times, reactivation, indexed by did
    """
    valid = tl.loc[tl["status_cat"] != "error"]
    g = tl.groupby("did")
    out = pd.DataFrame({
        "n_check_days": g.size(),
        "first_check_ts": g["checked_ts"].min(),
        "last_check_ts": g["checked_ts"].max(),
    })
    gv = valid.groupby("did")
    out["n_valid_checks"] = gv.size()
    out["n_valid_checks"] = out["n_valid_checks"].fillna(0).astype(int)
    out["valid_span_days"] = ((gv["checked_ts"].max() - gv["checked_ts"].min())
                              .dt.total_seconds() / 86400)
    out["last_status"] = gv["status_cat"].last()
    for cat in ("takendown", "suspended", "deactivated", "not_found"):
        hit = valid.loc[valid["status_cat"] == cat]
        out[f"ever_{cat}"] = out.index.isin(hit["did"])
        out[f"first_{cat}_ts"] = hit.groupby("did")["checked_ts"].min()
    out["all_valid_active"] = gv["status_cat"].agg(lambda s: bool((s == "active").all()))
    out["reactivated"] = gv["status_cat"].agg(came_back)
    out["n_status_changes"] = gv["status_cat"].agg(lambda s: int((s != s.shift()).sum() - 1))
    for c in ("label_strict_takedown", "label_broad_inauthentic", "label_churn",
              "is_self_declared_bot", "is_bot_labeled"):
        out[f"collector_{c}"] = g[c].agg(lambda s: bool(s.fillna(False).any()))
    out["collector_last_category"] = g["label_category"].last()
    for c in ("all_valid_active", "reactivated"):
        out[c] = out[c].fillna(False).astype(bool)
    return out


def fuse_labels(accounts_index: pd.Index, stat: pd.DataFrame, labs: pd.DataFrame,
                profiles: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Combine status, labels, and profile flags into the targets y_strict, y_coord, and y_broad, a label_state
    explaining each account, the positive evidence, and label_first_ts, the earliest positive evidence.
    Features must use only activity before label_first_ts.

    :param accounts_index: Index, all account DIDs
    :param stat: DataFrame, status summary
    :param labs: DataFrame, label summary
    :param profiles: DataFrame, raw profiles
    :param cfg: Config, negative thresholds
    :returns: DataFrame, one row per account with targets and evidence
    """
    y = pd.DataFrame(index=accounts_index.rename("did"))
    y = y.join(stat).join(labs)
    prof = profiles.drop_duplicates("did").set_index("did")
    for c in ("label_flag_takedown", "label_flag_suspend", "label_flag_spam"):
        y[f"profile_{c}"] = prof[c].reindex(y.index).fillna(False).astype(bool) if c in prof else False

    strict = (flag(y, "ever_takendown") | flag(y, "ever_suspended") | flag(y, "has_strict_mod_label")
              | flag(y, "collector_label_strict_takedown") | flag(y, "profile_label_flag_takedown")
              | flag(y, "profile_label_flag_suspend"))
    coord = strict | flag(y, "has_coord_mod_label") | flag(y, "profile_label_flag_spam")
    ended_gone = y["last_status"].isin(["deactivated", "not_found"]) & ~flag(y, "reactivated")
    # the collector's broad flag fires on any deactivation, so returning accounts are unknown
    broad = coord | ended_gone | (flag(y, "collector_label_broad_inauthentic") & ~flag(y, "reactivated"))

    n_valid = y["n_valid_checks"].fillna(0)
    span = y["valid_span_days"].fillna(0)
    clean = (flag(y, "all_valid_active") & ~flag(y, "has_any_negative_mod_label") & ~broad)
    negative = (clean & (n_valid >= cfg.min_valid_checks_for_negative)
                & (span >= cfg.min_check_span_days_for_negative))

    def target(pos):
        t = pd.Series(float("nan"), index=y.index)
        t[negative] = 0.0
        t[pos] = 1.0
        return t

    y["y_strict"] = target(strict)
    y["y_coord"] = target(coord)
    y["y_broad"] = target(broad)

    state = pd.Series("unknown_other", index=y.index)
    state[y["n_check_days"].isna()] = "unknown_never_checked"
    state[y["n_check_days"].notna() & (n_valid == 0)] = "unknown_only_failed_checks"
    state[clean & ~negative & (n_valid > 0)] = "unknown_too_few_checks"
    state[flag(y, "reactivated") & ~coord] = "unknown_reactivated"
    state[negative] = "negative"
    state[broad & ~coord] = "positive_broad_only"
    state[coord & ~strict] = "positive_coord_label"
    state[strict] = "positive_strict"
    y["label_state"] = state

    evidence_cols = {
        "status_takedown": flag(y, "ever_takendown"), "status_suspended": flag(y, "ever_suspended"),
        "mod_strict_label": flag(y, "has_strict_mod_label"), "mod_coord_label": flag(y, "has_coord_mod_label"),
        "profile_spam_flag": flag(y, "profile_label_flag_spam"),
        "collector_strict": flag(y, "collector_label_strict_takedown"),
        "collector_broad": flag(y, "collector_label_broad_inauthentic"),
        "ended_deactivated_or_deleted": ended_gone,
    }
    ev = pd.DataFrame(evidence_cols)
    y["label_evidence"] = ev.apply(lambda r: [k for k, v in r.items() if v], axis=1)
    times = pd.concat([y.get("first_takendown_ts"), y.get("first_suspended_ts"),
                       y.get("first_mod_label_ts")], axis=1)
    y["label_first_ts"] = times.min(axis=1)
    y.loc[~coord, "label_first_ts"] = pd.NaT
    return y.reset_index()
