"""Execution verifier: runs every generated gold query and decides whether the turn is acceptable.

Checks, in order (the first failure is reported back to the LLM as a repair instruction):

    empty_sql            a data turn without SQL
    parse_error          not a single valid SQLite query (prose, code fences, two statements, ...)
    exec_error           SQLite raises an error
    empty_result         no rows, or only NULLs
    foreign_table        uses a table outside the turn's thread
    return_mismatch      a return turn does not restore the target turn's state
    noop_edit            a refine/override/drop leaves the result unchanged
    result_ref_missing   a result-reference turn does not use a value shown in the referenced result
    result_ref_leaked    ... or names that value in the utterance instead of pointing at it

On success the verdict carries the tool output that later turns (and the dataset) see: column names, the
first rows, the row count and an order-insensitive hash.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from ..atoms import atomize, kind, literals
from ..db import Database, _norm_val

EDIT_TYPES = ("refine", "override", "drop")


@dataclass
class ToolOutput:
    columns: list[str]
    rows: list[list[Any]]        # first ``preview_rows`` rows, JSON-safe values
    num_rows: int
    hash: str                    # order-insensitive hash of all rows
    signature: str               # order-sensitive hash (no-op detection)

    def render(self, max_cell: int = 40) -> str:
        """Compact text form used in prompts and result-bearing histories."""
        def cell(v: Any) -> str:
            s = "NULL" if v is None else str(v)
            return s if len(s) <= max_cell else s[:max_cell - 3] + "..."
        head = " | ".join(self.columns)
        body = "\n".join(f"      {i + 1}. " + " | ".join(cell(v) for v in r) for i, r in enumerate(self.rows))
        more = f"\n      ... ({self.num_rows - len(self.rows)} more rows)" if self.num_rows > len(self.rows) else ""
        return f"RESULT ({self.num_rows} row{'s' if self.num_rows != 1 else ''}): {head}\n{body}{more}"


@dataclass
class Verdict:
    ok: bool
    code: str = "ok"
    message: str = ""
    output: ToolOutput | None = None
    atoms: set[str] = field(default_factory=set)
    result_ref: dict | None = None   # {value, origin_turn, row, column}


def _json_safe(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode(errors="ignore")
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


def _norm_lit(v: Any) -> str:
    v = _norm_val(v)
    return str(v).strip().lower()


class Verifier:
    def __init__(self, db: Database, preview_rows: int = 5, timeout_s: float = 10.0):
        self.db = db
        self.preview_rows = preview_rows
        self.timeout_s = timeout_s
        self.schema = db.column_map()

    # ------------------------------------------------------------------------------
    def run(self, sql: str) -> tuple[ToolOutput | None, str | None]:
        """Execute ``sql``; return (tool output, None) or (None, error message)."""
        res = self.db.execute(sql, timeout_s=self.timeout_s)
        if not res.ok:
            return None, res.error
        norm = [tuple(_norm_val(v) for v in r) for r in res.rows]
        out = ToolOutput(
            columns=list(res.columns),
            rows=[[_json_safe(v) for v in r] for r in res.rows[:self.preview_rows]],
            num_rows=len(res.rows),
            hash=hashlib.sha1("\n".join(sorted(repr(r) for r in norm)).encode()).hexdigest()[:16],
            signature=hashlib.sha1(repr(norm).encode()).hexdigest()[:16],
        )
        return out, None if not res.empty else "empty"

    # ------------------------------------------------------------------------------
    def verify(self, *, turn_type: str, thread: int | None, thread_tables: list[str], user_query: str, sql: str,
               history: list[dict], return_to_turn: int | None = None, ref_turn: int | None = None) -> Verdict:
        """``history``: earlier verified turns as dicts with turn_index, thread, sql_query, output (ToolOutput)."""
        sql = sql.strip().rstrip(";")
        if not sql:
            return Verdict(False, "empty_sql", "The SQL query is empty but this is not a chitchat turn.")
        atoms = atomize(sql, self.schema)
        if atoms is None:
            return Verdict(False, "parse_error",
                           "The SQL is not a single valid SQLite query (no prose, no code fences, one statement).")
        out, err = self.run(sql)
        if out is None:
            return Verdict(False, "exec_error", f"SQLite error: {err}", atoms=atoms)
        if err == "empty":
            return Verdict(False, "empty_result",
                           "The query returns no rows (or only NULLs). Use values from the column profiles and "
                           "one of the verified filters that still return rows.", output=out, atoms=atoms)
        allowed = {t.lower() for t in thread_tables}
        used = {a[6:] for a in atoms if a.startswith("table:")}
        if allowed and not used <= allowed:
            return Verdict(False, "foreign_table",
                           f"Uses tables outside this thread ({sorted(used - allowed)}); only use {sorted(allowed)}.",
                           output=out, atoms=atoms)

        by_idx = {h["turn_index"]: h for h in history}
        if turn_type == "return" and return_to_turn in by_idx:
            target = by_idx[return_to_turn]
            t_atoms = atomize(target["sql_query"], self.schema) or set()
            need = {a for a in t_atoms if kind(a) in ("where", "having", "group", "join")}
            missing = need - atoms
            if len(missing) > 1 or (need and missing == need):
                return Verdict(False, "return_mismatch",
                               f"A return turn must restore the state of the earlier query "
                               f"({target['sql_query']}); missing: {sorted(missing)}.", output=out, atoms=atoms)

        if turn_type in EDIT_TYPES:
            prev = next((h for h in reversed(history) if h.get("thread") == thread and h.get("output")), None)
            if prev is not None and prev["output"].signature == out.signature \
                    and _norm_sql(prev["sql_query"]) != _norm_sql(sql):
                return Verdict(False, "noop_edit",
                               "This edit returns exactly the same result as the thread's previous query (a no-op "
                               "constraint). Make a real change: different rows, columns, grouping or order.",
                               output=out, atoms=atoms)

        ref = None
        if ref_turn is not None and ref_turn in by_idx and by_idx[ref_turn].get("output"):
            state = next((h for h in reversed(history) if h.get("thread") == thread and h.get("output")), None)
            ref, problem = self._check_result_ref(by_idx[ref_turn], atoms, user_query,
                                                  state["sql_query"] if state else "")
            if problem:
                return Verdict(False, problem[0], problem[1], output=out, atoms=atoms)
        return Verdict(True, output=out, atoms=atoms, result_ref=ref)

    # ------------------------------------------------------------------------------
    def _check_result_ref(self, ref: dict, atoms: set[str], utterance: str, state_sql: str):
        """The SQL must use a value shown in the referenced turn's rows that is not already part of the SQL
        state (the referenced query or the thread's current query): it must come from the tool output."""
        shown: dict[str, tuple[int, str, Any]] = {}
        for i, row in enumerate(ref["output"].rows):
            for col, v in zip(ref["output"].columns, row):
                if v is not None:
                    shown.setdefault(_norm_lit(v), (i, col, v))
        ref_lits = {_norm_lit(x) for q in (ref["sql_query"], state_sql)
                    for a in (atomize(q, self.schema) or set()) for x in literals(a)}
        used = [x for a in atoms if kind(a) in ("where", "having") for x in literals(a)]
        hits = [(x, shown[_norm_lit(x)]) for x in used if _norm_lit(x) in shown and _norm_lit(x) not in ref_lits]
        if not hits:
            return None, ("result_ref_missing",
                          "This turn must refer to a specific value SHOWN in the result of the referenced turn "
                          f"(e.g. 'the second one', 'that top {ref['output'].columns[0]}') and its SQL must filter on "
                          "that exact value.")
        _, (row, col, value) = hits[0]
        if len(str(value)) >= 3 and str(value).lower() in utterance.lower():
            return None, ("result_ref_leaked",
                          f"The utterance names the value {value!r}. Point at it instead, by position or role in "
                          "the earlier result ('the second one', 'the biggest of those'), without naming it.")
        return {"value": value, "origin_turn": ref["turn_index"], "row": row, "column": col}, None
