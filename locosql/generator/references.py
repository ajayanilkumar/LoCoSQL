"""Tool-output references: decide, in code and from real results, what the analyst asks about next.

When a planned turn references an earlier tool output, :func:`pick_target` looks at the results the analyst
has actually seen so far and chooses:

* a **source result**: near (1-4 turns back), mid (5-14) or far (15+), sampled by ``distance_weights``. It
  can come from another thread ("that country with the oldest independence date from before") when its
  values exist in the current thread's tables;
* a **salient row**: the highest or lowest value of a measure, a clear outlier, or the only row with some
  category. This is what an analyst remembers about a row;
* the **identifying value** of that row (e.g. a name). It must appear in no earlier SQL or utterance, so it
  is known only from the tool output. It must also be usable as a filter on the current thread's tables
  and keep the current query non-empty.

The target is injected into the plan line for the LLM (see ``prompts.describe_spec``) and checked by the
verifier. ``style`` is ``descriptive`` ("the language most people there speak": the value must not be
named) or ``named`` ("tell me more about Papiamento": named, but known only from the earlier output).
"""

from __future__ import annotations

import random
import statistics
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..db import Database
from .grounding import ID_NAME, _alias_map, _count_query, _lit, _q
from .verifier import norm_literal

DISTANCE_BUCKETS = {"near": (1, 4), "mid": (5, 14), "far": (15, 10 ** 9)}


@dataclass
class RefTarget:
    origin_turn: int
    distance: int
    row: int                  # 0-based row in the source result
    column: str               # result column holding the value
    value: Any
    descriptor: str           # what makes the row memorable, e.g. "had the highest Percentage (76.7)"
    style: str                # descriptive | named
    filter_table: str
    filter_column: str
    filter_sql: str           # predicate as it must appear (aliases resolved for the base query)
    filter_display: str       # e.g. countrylanguage.Language = 'Papiamento'
    cross_thread: bool
    row_text: str             # the full source row, "(Language=Papiamento, Percentage=76.7)"

    def record(self) -> dict:
        d = asdict(self)
        for k in ("filter_sql", "row_text"):
            d.pop(k)
        return d


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float)):
        return True
    try:
        float(str(v))
        return True
    except ValueError:
        return False


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return " ".join(str(v).split()).replace("|", "/")  # one line, no column separators


def salient_rows(columns: list[str], rows: list[list[Any]]) -> list[tuple[int, str, str]]:
    """(row index, what makes it memorable, the column that makes it so) for rows that stand out.
    Identifier columns (IDs, keys) never make a row memorable."""
    n = len(rows)
    out: list[tuple[int, str, str]] = []
    if n < 2:
        return out
    for j, col in enumerate(columns):
        if ID_NAME.search(col.split("(")[-1].strip(") ")):
            continue
        vals = [r[j] for r in rows]
        nums = [(i, float(v)) for i, v in enumerate(vals) if _is_num(v)]
        if len(nums) >= max(2, 0.8 * n) and len({x for _, x in nums}) > 1:
            i_max = max(nums, key=lambda p: p[1])[0]
            i_min = min(nums, key=lambda p: p[1])[0]
            out.append((i_max, f"had the highest {col} in that result ({_fmt(vals[i_max])})", col))
            out.append((i_min, f"had the lowest {col} in that result ({_fmt(vals[i_min])})", col))
            med = statistics.median(x for _, x in nums)
            if med > 0:
                for i, x in nums:
                    if x >= 3 * med and i != i_max:
                        out.append((i, f"stood out with a much larger {col} than the rest ({_fmt(vals[i])})", col))
                        break
        elif n >= 3:
            counts: dict[Any, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            if 1 < len(counts) < n:  # a repeated category column with a one-off value
                for i, v in enumerate(vals):
                    if v is not None and counts[v] == 1:
                        out.append((i, f"was the only one with {col} = {_fmt(v)}", col))
                        break
    return out


def is_code(v: Any) -> bool:
    """Short codes and numbers ('CHN', 'A12', 42) are read off a result, not said aloud by name."""
    s = str(v)
    return _is_num(v) or (len(s) <= 5 and not any(ch.islower() for ch in s))


def _identifying(columns: list[str], row: list[Any], exclude: str = "") -> list[tuple[str, Any]]:
    """Cells that could identify the row, most human-readable first: names, then codes, then integers.
    ``exclude``: the column that made the row memorable (describing by it would give the value away)."""
    cells = [(c, v) for c, v in zip(columns, row) if c != exclude]
    text = [(c, v) for c, v in cells if isinstance(v, str) and not _is_num(v) and 2 <= len(v) <= 60
            and "\n" not in v and v == v.strip()]
    text.sort(key=lambda cv: (is_code(cv[1]), not any(k in cv[0].lower() for k in ("name", "title")), -len(cv[1])))
    ints = [(c, v) for c, v in cells if isinstance(v, int) and not isinstance(v, bool)]
    return text + ints


@lru_cache(maxsize=20000)
def _locate(path: str, db_id: str, tables: tuple[str, ...], value: Any) -> tuple[tuple[str, str], ...]:
    """(table, column) pairs among ``tables`` that contain ``value``."""
    db = Database(db_id, Path(path).parent.parent)
    con = db.connect()
    hits = []
    try:
        for t in tables:
            for c in db.tables[t].columns:
                try:
                    if con.execute(f"SELECT 1 FROM {_q(t)} WHERE {_q(c.name)} = ? LIMIT 1", (value,)).fetchone():
                        hits.append((t, c.name))
                except Exception:  # noqa: BLE001
                    continue
    finally:
        con.close()
    return tuple(hits)


def _usable(db: Database, base_sql: str | None, table: str, column: str, value: Any) -> tuple[str, str] | None:
    """(predicate for base_sql, display predicate) if filtering on value keeps base_sql non-empty AND actually
    narrows it (otherwise the reference would be a no-op)."""
    display = f"{table}.{column} = {_lit(value)}"
    if not base_sql:
        return f"{_q(table)}.{_q(column)} = {_lit(value)}", display
    alias = _alias_map(base_sql).get(table.lower())
    pred = f"{_q(alias or table)}.{_q(column)} = {_lit(value)}"
    q, q0 = _count_query(base_sql, pred), _count_query(base_sql, "1 = 1")
    if q is None or q0 is None:
        return None
    r, r0 = db.execute(q), db.execute(q0)
    if not (r.ok and r0.ok and r.rows and r0.rows) or not r.rows[0][0] or r.rows[0][0] >= r0.rows[0][0]:
        return None
    return pred, display


def pick_target(db: Database, *, turn_index: int, thread: int, thread_tables: list[str], base_sql: str | None,
                history: list[dict], rng: random.Random, distance_weights: dict[str, float],
                named_rate: float = 0.35, cross_thread: bool = True, max_sources: int = 12) -> RefTarget | None:
    """Choose what the turn at ``turn_index`` asks about from an earlier result (None if nothing fits)."""
    used = {norm_literal(x) for h in history for x in h.get("literals", ())}
    said = " ".join(h["user_query"].lower() for h in history)
    sources = [h for h in history if h.get("output") is not None and h["output"].num_rows >= 2
               and (cross_thread or h.get("thread") == thread)]
    if not sources:
        return None
    buckets = [b for b in distance_weights if distance_weights[b] > 0]
    bucket = rng.choices(buckets, weights=[distance_weights[b] for b in buckets])[0]
    lo, hi = DISTANCE_BUCKETS[bucket]
    inside = [h for h in sources if lo <= turn_index - h["turn_index"] <= hi]
    rng.shuffle(inside)
    rest = sorted((h for h in sources if h not in inside),
                  key=lambda h: min(abs(turn_index - h["turn_index"] - lo), abs(turn_index - h["turn_index"] - hi)))
    # same-thread sources first within each group: cross-thread values rarely exist in other tables
    ordered = sorted(inside, key=lambda h: h.get("thread") != thread) + rest
    for src in ordered[:max_sources]:
        out = src["output"]
        sal = salient_rows(out.columns, out.rows)
        rng.shuffle(sal)
        plain = [(i, "", "") for i in rng.sample(range(len(out.rows)), k=min(4, len(out.rows)))]
        for row, desc, salient_col in sal + plain:
            for col, val in _identifying(out.columns, out.rows[row], exclude=salient_col):
                if not desc and is_code(val):
                    continue  # a code can only be referred to by describing its row
                nv = norm_literal(val)
                if nv in used or (len(str(val)) >= 3 and str(val).lower() in said):
                    continue
                for table, column in _locate(str(db.path), db.db_id, tuple(thread_tables), val):
                    got = _usable(db, base_sql, table, column, val)
                    if got is None:
                        continue
                    style = "descriptive" if desc and (is_code(val) or rng.random() >= named_rate) else "named"
                    return RefTarget(
                        origin_turn=src["turn_index"], distance=turn_index - src["turn_index"], row=row,
                        column=col, value=val, descriptor=desc or f"appeared in that result with {col} = {_fmt(val)}",
                        style=style, filter_table=table, filter_column=column, filter_sql=got[0],
                        filter_display=got[1], cross_thread=src.get("thread") != thread,
                        row_text="(" + ", ".join(f"{c}={_fmt(v)}" for c, v in zip(out.columns, out.rows[row])) + ")")
    return None
