"""Execution verifier: runs every generated gold query and decides whether the turn is acceptable.

Checks, in order (the first failure goes back to the LLM as a repair instruction):

    empty_sql             a data turn without SQL
    parse_error           not a single valid SQLite query (prose, code fences, two statements, ...)
    exec_error            SQLite raises an error
    empty_result          no rows, or only NULLs
    foreign_table         uses a table outside the turn's thread
    return_mismatch       a return turn does not restore the target turn's state
    noop_edit             a refine/override/drop leaves the result unchanged
    tool_ref_missing      a tool-output reference does not filter on the referenced value
    tool_ref_leaked       a *descriptive* reference names the value instead of describing it

On success the verdict carries the tool output: column names, up to ``keep_rows`` rows (stored in the
dataset and shown in long-context histories), the row count and an order-insensitive hash.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from ..atoms import atomize, kind, literals
from ..db import Database, _norm_val
from ..render import render_result

EDIT_TYPES = ("refine", "override", "drop")


@dataclass
class ToolOutput:
    columns: list[str]
    rows: list[list[Any]]        # first ``keep_rows`` rows, JSON-safe
    num_rows: int
    hash: str                    # order-insensitive hash of ALL rows
    signature: str               # order-sensitive hash of ALL rows (no-op detection)

    def render(self, max_rows: int | None = None) -> str:
        return render_result(self.columns, self.rows, self.num_rows, max_rows, max_cell=40)


@dataclass
class Verdict:
    ok: bool
    code: str = "ok"
    message: str = ""
    output: ToolOutput | None = None
    atoms: set[str] = field(default_factory=set)


def _json_safe(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode(errors="ignore")
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


def norm_literal(v: Any) -> str:
    return " ".join(str(_norm_val(v)).split()).lower()


def sql_literals(sql: str, schema: dict, kinds: tuple[str, ...] = ("where", "having")) -> set[str]:
    """Normalized literals of the WHERE/HAVING atoms of ``sql``."""
    return {norm_literal(x) for a in (atomize(sql, schema) or set()) if kind(a) in kinds for x in literals(a)}


class Verifier:
    def __init__(self, db: Database, keep_rows: int = 50, timeout_s: float = 10.0):
        self.db = db
        self.keep_rows = keep_rows
        self.timeout_s = timeout_s
        self.schema = db.column_map()

    def run(self, sql: str) -> tuple[ToolOutput | None, str | None]:
        """Execute ``sql``; return (tool output, None), (tool output, "empty") or (None, error message)."""
        res = self.db.execute(sql, timeout_s=self.timeout_s)
        if not res.ok:
            return None, res.error
        norm = [tuple(_norm_val(v) for v in r) for r in res.rows]
        out = ToolOutput(
            columns=list(res.columns),
            rows=[[_json_safe(v) for v in r] for r in res.rows[:self.keep_rows]],
            num_rows=len(res.rows),
            hash=hashlib.sha1("\n".join(sorted(repr(r) for r in norm)).encode()).hexdigest()[:16],
            signature=hashlib.sha1(repr(norm).encode()).hexdigest()[:16],
        )
        return out, "empty" if res.empty else None

    def verify(self, *, turn_type: str, thread: int | None, thread_tables: list[str], user_query: str, sql: str,
               history: list[dict], return_to_turn: int | None = None, ref=None) -> Verdict:
        """``history``: earlier verified turns (turn_index, thread, sql_query, output).
        ``ref``: the :class:`references.RefTarget` this turn must use, if any."""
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

        if ref is not None:
            if norm_literal(ref.value) not in sql_literals(sql, self.schema):
                return Verdict(False, "tool_ref_missing",
                               f"This turn is about {ref.column} = {ref.value!r} from an earlier result; the SQL must "
                               f"filter on it ({ref.filter_display}).", output=out, atoms=atoms)
            if ref.style == "descriptive" and len(str(ref.value)) >= 3 \
                    and str(ref.value).lower() in user_query.lower():
                return Verdict(False, "tool_ref_leaked",
                               f"The utterance names {ref.value!r}. Describe it instead, the way an analyst "
                               f"remembers it from the earlier result ({ref.descriptor}), without naming it.",
                               output=out, atoms=atoms)
        return Verdict(True, output=out, atoms=atoms)
