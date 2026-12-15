"""Per-turn scoring and aggregate metrics for LoCoSQL evaluation.

Per SQL turn:
  ex            execution match against the gold result (order-sensitive iff gold has ORDER BY)
  state_p/r     precision/recall of the predicted query's non-table atoms against the gold atoms
  stale         predicted filters (WHERE/HAVING atoms) that are NOT in the gold query but DID occur in an
                earlier gold query of the dialogue: constraints wrongly carried over (e.g. after a topic
                switch, a drop, or an override). The *stale-filter rate* is the share of turns with >= 1.
  scr           summary constraint recall: share of the turn's gold required-context atoms that can be
                recovered from the memory text the system had when answering (recursive summary etc.)
Per non-SQL turn:
  abstained     the system produced no SQL for a chitchat / non-data turn

Aggregates (``aggregate``): overall EX, EX by turn-position bucket, EX by dependency-distance bucket,
EX on elliptical vs explicit turns, on topic returns and switches, stale-filter rate, state P/R/F1,
chitchat abstention, SCR and its correlation with EX.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from ..atoms import columns, is_filter, kind, literals

POSITION_BINS = [(0, 9), (10, 19), (20, 29), (30, 39), (40, 49)]
DISTANCE_BINS = [("0 (no dep.)", 0, 0), ("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), ("10+", 10, 10_000)]


def state_pr(pred: set[str] | None, gold: set[str]) -> tuple[float, float]:
    g = {a for a in gold if kind(a) != "table"}
    p = {a for a in (pred or set()) if kind(a) != "table"}
    if not p and not g:
        return 1.0, 1.0
    tp = len(p & g)
    return (tp / len(p) if p else 0.0), (tp / len(g) if g else 1.0)


def stale_filters(pred: set[str] | None, gold: set[str], earlier_gold: set[str]) -> list[str]:
    return sorted(a for a in (pred or set()) if is_filter(a) and a not in gold and a in earlier_gold)


_WORD = re.compile(r"[a-z0-9]+")


def atom_recoverable(atom: str, text: str) -> bool:
    """Lexical test: does the memory text carry this constraint? All literals must appear, and at least
    one token of each column name (constraints without literals need their column tokens)."""
    t = text.lower()
    words = set(_WORD.findall(t))
    for lit in literals(atom):
        if lit.strip() and lit.lower().strip() not in t:
            return False
    cols = columns(atom)
    for c in cols:
        toks = [x for x in re.split(r"[_.]", c.split(".")[-1]) if len(x) >= 2]
        if toks and not any(x in words or x in t for x in toks):
            return False
    return bool(cols or literals(atom))


def scr(required: list[str], memory: str) -> float | None:
    if not required:
        return None
    return sum(atom_recoverable(a, memory) for a in required) / len(required)


# --------------------------------------------------------------------------------------
def _bucket_pos(i: int) -> str:
    for lo, hi in POSITION_BINS:
        if lo <= i <= hi:
            return f"{lo + 1}-{hi + 1}"
    return f"{POSITION_BINS[-1][1] + 2}+"


def _bucket_dist(d: int) -> str:
    for name, lo, hi in DISTANCE_BINS:
        if lo <= d <= hi:
            return name
    return DISTANCE_BINS[-1][0]


def _mean(s: pd.Series) -> float | None:
    s = s.dropna()
    return round(100 * float(s.mean()), 1) if len(s) else None


def aggregate(records: list[dict]) -> dict:
    """Aggregate per-turn records (as written by the runner) into the paper's metrics."""
    df = pd.DataFrame(records)
    sql = df[df.is_sql_turn].copy()
    nonsql = df[~df.is_sql_turn]
    sql["pos_bucket"] = sql.turn.map(_bucket_pos)
    sql["dist_bucket"] = sql.max_distance.map(_bucket_dist)
    p, r = sql.state_p.mean(), sql.state_r.mean()
    out = {
        "n_dialogues": int(df.dialogue_id.nunique()),
        "n_sql_turns": int(len(sql)),
        "EX": _mean(sql.ex),
        "EX_ctx_dependent": _mean(sql[sql.context_dependent].ex),
        "EX_ctx_free": _mean(sql[~sql.context_dependent].ex),
        "EX_by_position": {k: _mean(g.ex) for k, g in sql.groupby("pos_bucket", sort=False)},
        "EX_by_distance": {name: _mean(sql[sql.dist_bucket == name].ex) for name, _, _ in DISTANCE_BINS},
        "stale_filter_rate": _mean(sql.n_stale > 0),
        "stale_filter_rate_after_switch": _mean(sql[sql.is_switch | sql.is_return].n_stale > 0),
        "state_P": round(100 * p, 1), "state_R": round(100 * r, 1),
        "state_F1": round(100 * 2 * p * r / (p + r), 1) if p + r else 0.0,
        "pred_exec_error_rate": _mean(~sql.pred_exec_ok.astype(bool)),
        "abstention_on_non_sql": _mean(nonsql.abstained) if len(nonsql) else None,
        "context_tokens_per_turn": round(float(df.context_tokens.mean()), 1),
    }
    if "elliptical" in sql and sql.elliptical.notna().any():
        out["EX_elliptical"] = _mean(sql[sql.elliptical == True].ex)  # noqa: E712
        out["EX_explicit"] = _mean(sql[sql.elliptical == False].ex)  # noqa: E712
    if "tool_ref" in sql and sql.tool_ref.notna().any():
        refs = sql[sql.tool_ref == True]  # noqa: E712
        out["EX_tool_output_ref"] = _mean(refs.ex)
        out["EX_no_tool_output_ref"] = _mean(sql[sql.tool_ref == False].ex)  # noqa: E712
        out["EX_tool_ref_by_distance"] = {name: _mean(refs[refs.tool_ref_distance.map(_bucket_dist) == name].ex)
                                          for name, _, _ in DISTANCE_BINS}
        out["EX_tool_ref_by_style"] = {k: _mean(g.ex) for k, g in refs.groupby("tool_ref_style")}
    out["EX_return"] = _mean(sql[sql.is_return].ex)
    out["EX_switch"] = _mean(sql[sql.is_switch & ~sql.is_return].ex)
    if "turn_type" in sql and sql.turn_type.notna().any():
        out["EX_by_turn_type"] = {k: _mean(g.ex) for k, g in sql.groupby("turn_type")}
    if "scr" in sql and sql.scr.notna().any():
        s = sql[sql.scr.notna()]
        out["SCR"] = round(100 * float(s.scr.mean()), 1)
        out["SCR_vs_EX"] = correlation(s.scr, s.ex)
        if "judge" in s and s.judge.notna().any():
            j = s[s.judge.notna()]
            out["JUDGE_mean"] = round(float(j.judge.mean()), 2)
            out["JUDGE_vs_EX"] = correlation(j.judge, j.ex)
            out["SCR_vs_EX_on_judged"] = correlation(j.scr, j.ex)
    return out


def correlation(x: pd.Series, ex: pd.Series) -> dict:
    """Point-biserial correlation and ROC-AUC of a continuous score predicting execution success."""
    x, y = np.asarray(x, float), np.asarray(ex, bool)
    if len(set(y)) < 2 or np.std(x) == 0:
        return {"r_pb": None, "p": None, "auc": None, "n": int(len(x))}
    rpb, pval = stats.pointbiserialr(y, x)
    pos, neg = x[y], x[~y]
    auc = stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))  # AUC = U / (n1 n2)
    return {"r_pb": round(float(rpb), 3), "p": float(pval), "auc": round(float(auc), 3), "n": int(len(x))}
