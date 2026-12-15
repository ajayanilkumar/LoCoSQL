"""Database grounding injected into the generation prompts.

Three injections, all computed from the SQLite file before any LLM call:

1. **Column profiles** (:func:`grounded_schema`): every column of the session's tables with its type, key
   role, distinct count, and either example values (categorical/text) or the observed range and median
   (numeric/date). Values are copied from the database, so the LLM never has to invent a literal.
2. **Verified WHERE clauses** (:func:`candidate_filters`): predicates such as ``country.Continent = 'Asia'``
   or ``city.Population > 167051``, each executed against the database with its row count. Only selective,
   non-empty predicates are kept.
3. **State-conditioned filters** (:func:`conditioned_filters`): the subset of (2) that still returns rows
   when ANDed onto a thread's current query. This is what keeps long refinement chains from drifting into
   empty results, the main failure of v0 (59% empty gold results).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from ..db import Database, _fmt

ID_NAME = re.compile(r"(^id$|_id$|^id_|[a-z]Id$|ID$)")
DATE_VALUE = re.compile(r"^\d{4}-\d{2}(-\d{2})?")


@dataclass
class ColumnProfile:
    table: str
    column: str
    type: str
    role: str                    # pk | fk | id | numeric | date | categorical | text
    n_distinct: int = 0
    n_null: int = 0
    top_values: list[tuple[Any, int]] = field(default_factory=list)
    minimum: Any = None
    maximum: Any = None
    median: Any = None
    quartiles: tuple[Any, Any, Any] | None = None


@dataclass
class FilterCandidate:
    table: str
    column: str
    sql: str                     # predicate with table-qualified column, e.g. "city"."Population" > 1000
    display: str                 # the same predicate as shown to the LLM: city.Population > 1000
    rows: int                    # rows of the table that satisfy it


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _lit(v: Any) -> str:
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else f"{v:.6g}"
    return "'" + str(v).replace("'", "''") + "'"


def _is_number(v: Any) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return True
    try:
        float(str(v))
        return True
    except ValueError:
        return False


def _open(path: str, db_id: str) -> Database:
    return Database(db_id, Path(path).parent.parent)


# --------------------------------------------------------------------------------------
# Column profiles
# --------------------------------------------------------------------------------------
def profile_table(db: Database, table: str, top_k: int = 6) -> list[ColumnProfile]:
    return list(_profile_table(str(db.path), db.db_id, table, top_k))


@lru_cache(maxsize=4096)
def _profile_table(path: str, db_id: str, table: str, top_k: int) -> tuple[ColumnProfile, ...]:
    db = _open(path, db_id)
    tb = db.tables[table]
    fk_cols = {fk.column.lower() for fk in tb.fks}
    con = db.connect()
    out = []
    try:
        for c in tb.columns:
            col, t = _q(c.name), _q(table)
            n_distinct, n_null = con.execute(
                f"SELECT COUNT(DISTINCT {col}), SUM({col} IS NULL OR TRIM({col}) = '') FROM {t}").fetchone()
            top = con.execute(
                f"SELECT {col}, COUNT(*) c FROM {t} WHERE {col} IS NOT NULL AND TRIM({col}) != '' "
                f"GROUP BY {col} ORDER BY c DESC, {col} LIMIT {top_k}").fetchall()
            p = ColumnProfile(table, c.name, c.type, "text", n_distinct or 0, n_null or 0, [tuple(r) for r in top])
            numeric_type = any(k in c.type for k in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE"))
            vals = [r[0] for r in con.execute(
                f"SELECT {col} FROM {t} WHERE {col} IS NOT NULL AND TRIM({col}) != '' ORDER BY {col}").fetchall()]
            numeric_vals = [float(v) for v in vals if _is_number(v)]
            if c.pk:
                p.role = "pk"
            elif c.name.lower() in fk_cols:
                p.role = "fk"
            elif ID_NAME.search(c.name) and (numeric_type or n_distinct == tb.row_count):
                p.role = "id"
            elif numeric_vals and len(numeric_vals) >= 0.9 * len(vals) and (numeric_type or n_distinct > 12):
                p.role = "numeric"
                numeric_vals.sort()
                p.minimum, p.maximum = numeric_vals[0], numeric_vals[-1]
                p.median = statistics.median(numeric_vals)
                qs = statistics.quantiles(numeric_vals, n=4) if len(numeric_vals) >= 4 else [p.median] * 3
                if all(v.is_integer() for v in numeric_vals):  # integer column: integer thresholds
                    qs, p.median = [round(q) for q in qs], round(p.median)
                p.quartiles = (qs[0], qs[1], qs[2])
            elif vals and sum(bool(DATE_VALUE.match(str(v))) for v in vals) >= 0.9 * len(vals):
                p.role = "date"
                p.minimum, p.maximum = str(vals[0]), str(vals[-1])
                p.median = str(vals[len(vals) // 2])
            elif n_distinct and (n_distinct <= 40 or n_distinct <= 0.5 * tb.row_count):
                p.role = "categorical"
            out.append(p)
    finally:
        con.close()
    return tuple(out)


def _num(v: Any) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else f"{f:.4g}"


def grounded_schema(db: Database, tables: list[str], values_per_column: int = 6) -> str:
    """Schema block with per-column profiles: the 'columns and values' injection."""
    blocks = []
    for name in tables:
        tb = db.tables[name]
        lines = [f"TABLE {name}  ({tb.row_count} rows)"]
        w = max(len(c.name) for c in tb.columns)
        for p in profile_table(db, name, values_per_column):
            role = {"pk": "primary key", "fk": "foreign key", "id": "identifier"}.get(p.role, "")
            if p.role == "numeric":
                info = f"range {_num(p.minimum)} .. {_num(p.maximum)}, median {_num(p.median)}"
            elif p.role == "date":
                info = f"from {p.minimum} to {p.maximum}"
            elif p.top_values:
                more = "" if p.n_distinct <= len(p.top_values) else ", ..."
                info = f"{p.n_distinct} distinct; e.g. " + ", ".join(_fmt(v) for v, _ in p.top_values) + more
            else:
                info = "always empty"
            sep = "; " if role and info else ""
            lines.append(f"  {p.column.ljust(w)}  {p.type or 'TEXT':<9} {role}{sep}{info}")
        for fk in tb.fks:  # only joins inside this session's tables
            if fk.ref_table.lower() in {t.lower() for t in tables}:
                lines.append(f"  JOIN {name}.{fk.column} = {fk.ref_table}.{fk.ref_column}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------------------
# Verified WHERE clauses
# --------------------------------------------------------------------------------------
def _predicates(p: ColumnProfile, per_column: int) -> list[str]:
    col = f"{_q(p.table)}.{_q(p.column)}"
    preds: list[str] = []
    if p.role == "categorical":
        preds = [f"{col} = {_lit(v)}" for v, _ in p.top_values[:per_column]]
    elif p.role == "numeric" and p.quartiles:
        q1, q2, q3 = p.quartiles
        preds = [f"{col} > {_lit(round(q2, 2))}", f"{col} >= {_lit(round(q3, 2))}", f"{col} < {_lit(round(q1, 2))}",
                 f"{col} BETWEEN {_lit(round(q1, 2))} AND {_lit(round(q3, 2))}"][:per_column]
    elif p.role == "date" and p.median:
        preds = [f"{col} >= {_lit(p.median)}", f"{col} < {_lit(p.median)}"][:per_column]
    return preds


def _display(pred: str) -> str:
    return re.sub(r'"((?:[^"]|"")*)"', lambda m: m.group(1).replace('""', '"'), pred)


@lru_cache(maxsize=1024)
def _candidate_filters(path: str, db_id: str, table: str, per_column: int) -> tuple[FilterCandidate, ...]:
    db = _open(path, db_id)
    n = db.tables[table].row_count
    out = []
    con = db.connect()
    try:
        for p in profile_table(db, table):
            for pred in _predicates(p, per_column):
                try:
                    rows = con.execute(f"SELECT COUNT(*) FROM {_q(table)} WHERE {pred}").fetchone()[0]
                except Exception:  # noqa: BLE001 - odd column types; skip the predicate
                    continue
                if 0 < rows < n:
                    out.append(FilterCandidate(table, p.column, pred, _display(pred), rows))
    finally:
        con.close()
    return tuple(out)


def candidate_filters(db: Database, table: str, per_column: int = 3, limit: int = 18) -> list[FilterCandidate]:
    """Selective, non-empty predicates on one table, with row counts (executed, not guessed)."""
    cands = list(_candidate_filters(str(db.path), db.db_id, table, per_column))
    # spread the budget over columns: round-robin by column
    by_col: dict[str, list[FilterCandidate]] = {}
    for c in cands:
        by_col.setdefault(c.column, []).append(c)
    picked: list[FilterCandidate] = []
    while len(picked) < limit and any(by_col.values()):
        for col in list(by_col):
            if by_col[col] and len(picked) < limit:
                picked.append(by_col[col].pop(0))
    return picked


def _count_query(base_sql: str, pred: str) -> str | None:
    """``SELECT COUNT(*)`` over base_sql's FROM/JOIN/WHERE with ``pred`` ANDed on (None if not a plain SELECT)."""
    try:
        tree = sqlglot.parse_one(base_sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(tree, exp.Select) or (tree.args.get("from") or tree.args.get("from_")) is None:
        return None
    q = tree.copy()
    for k in ("group", "having", "order", "limit", "offset", "distinct"):
        q.set(k, None)
    q.set("expressions", [exp.Count(this=exp.Star())])
    try:
        q = q.where(sqlglot.parse_one(pred, read="sqlite"), append=True, copy=False)
    except Exception:  # noqa: BLE001
        return None
    return q.sql(dialect="sqlite")


def _alias_map(base_sql: str) -> dict[str, str]:
    """{table_lower: alias} for aliased tables in base_sql (``FROM city AS T1`` -> {'city': 'T1'})."""
    try:
        tree = sqlglot.parse_one(base_sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return {}
    return {t.name.lower(): t.alias for t in tree.find_all(exp.Table) if t.alias}


def conditioned_filters(db: Database, base_sql: str, candidates: list[FilterCandidate],
                        limit: int = 10) -> list[FilterCandidate]:
    """Candidates that still return rows when ANDed onto ``base_sql`` (a thread's current query).

    Candidates on columns the base query already constrains are skipped: they would override, not refine.
    """
    aliases = _alias_map(base_sql)
    lower_sql = base_sql.lower()
    out = []
    con = db.connect()
    try:
        for c in candidates:
            if c.column.lower() in lower_sql:
                continue
            pred = c.sql
            if c.table.lower() in aliases:
                pred = pred.replace(f"{_q(c.table)}.", f"{_q(aliases[c.table.lower()])}.", 1)
            q = _count_query(base_sql, pred)
            if q is None:
                continue
            try:
                rows = con.execute(q).fetchone()[0]
            except Exception:  # noqa: BLE001 - the base query's FROM does not contain this table
                continue
            if rows > 0:
                out.append(FilterCandidate(c.table, c.column, pred, c.display, rows))
            if len(out) >= limit:
                break
    finally:
        con.close()
    return out


def format_filters(cands: list[FilterCandidate]) -> str:
    return "\n".join(f"  {c.display}   -> {c.rows} rows" for c in cands) or "  (none found)"
