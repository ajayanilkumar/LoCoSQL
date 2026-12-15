"""SQLite database utilities: schema introspection, value sampling, execution, result comparison."""

from __future__ import annotations

import itertools
import math
import os
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_ROOT = Path(os.getenv("LOCOSQL_DB_ROOT", REPO_ROOT / "data" / "external" / "cosql" / "database"))
BIRD_DB_ROOT = REPO_ROOT / "data" / "external" / "bird" / "dev_20240627" / "dev_databases"
# Searched in order when a db_id is not under the root a caller passed (Spider/CoSQL first, then BIRD dev).
DB_ROOTS = [DEFAULT_DB_ROOT, BIRD_DB_ROOT]


def db_source(root: Path | str) -> str:
    return "bird" if "bird" in str(root).lower() else "spider_cosql"


@dataclass
class Column:
    name: str
    type: str
    pk: bool = False


@dataclass
class ForeignKey:
    table: str
    column: str
    ref_table: str
    ref_column: str


@dataclass
class Table:
    name: str
    columns: list[Column]
    row_count: int
    fks: list[ForeignKey] = field(default_factory=list)


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    elapsed: float = 0.0

    @property
    def empty(self) -> bool:
        """No rows, or every value is NULL (e.g. ``SELECT AVG(x)`` over an empty filter)."""
        return not self.rows or all(v is None for r in self.rows for v in r)


class Database:
    def __init__(self, db_id: str, db_root: Path | str = DEFAULT_DB_ROOT):
        self.db_id = db_id
        self.path = Path(db_root) / db_id / f"{db_id}.sqlite"
        if not self.path.exists():  # fall back to the other known database roots
            for root in DB_ROOTS:
                if (Path(root) / db_id / f"{db_id}.sqlite").exists():
                    self.path = Path(root) / db_id / f"{db_id}.sqlite"
                    break
            else:
                raise FileNotFoundError(self.path)
        self.root = self.path.parent.parent
        self.source = db_source(self.root)

    # ---- connection ---------------------------------------------------------------
    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        con.text_factory = lambda b: b.decode(errors="ignore")
        return con

    # ---- schema -------------------------------------------------------------------
    @property
    def tables(self) -> dict[str, Table]:
        return _introspect(str(self.path))

    def column_map(self) -> dict[str, list[str]]:
        """{table_lower: [col_lower, ...]} for the atomizer."""
        return {t.lower(): [c.name.lower() for c in tb.columns] for t, tb in self.tables.items()}

    def sample_values(self, table: str, column: str, k: int = 8) -> list[Any]:
        return _sample_values(str(self.path), table, column, k)

    def schema_prompt(self, tables: list[str] | None = None, values_per_column: int = 6) -> str:
        """CREATE TABLE-style schema with example values, for prompting."""
        out = []
        for name, tb in self.tables.items():
            if tables and name not in tables:
                continue
            lines = [f"CREATE TABLE {name} (  -- {tb.row_count} rows"]
            for c in tb.columns:
                ex = ""
                if values_per_column:
                    vals = self.sample_values(name, c.name, values_per_column)
                    if vals:
                        ex = "  -- e.g. " + ", ".join(_fmt(v) for v in vals)
                lines.append(f"  {c.name} {c.type}{' PRIMARY KEY' if c.pk else ''},{ex}")
            for fk in tb.fks:
                lines.append(f"  FOREIGN KEY ({fk.column}) REFERENCES {fk.ref_table}({fk.ref_column}),")
            lines[-1] = lines[-1].rstrip(",")
            lines.append(");")
            out.append("\n".join(lines))
        return "\n\n".join(out)

    # ---- execution ----------------------------------------------------------------
    def execute(self, sql: str, timeout_s: float = 10.0, max_rows: int = 20000) -> ExecResult:
        con = self.connect()
        deadline = time.monotonic() + timeout_s
        con.set_progress_handler(lambda: int(time.monotonic() > deadline), 20000)
        t0 = time.monotonic()
        try:
            cur = con.execute(sql)
            rows = cur.fetchmany(max_rows)
            cols = [d[0] for d in cur.description or []]
            return ExecResult(True, rows, cols, elapsed=time.monotonic() - t0)
        except Exception as e:  # noqa: BLE001 - sqlite raises several error types
            msg = "timeout" if time.monotonic() > deadline else str(e)
            return ExecResult(False, error=msg, elapsed=time.monotonic() - t0)
        finally:
            con.close()


# --------------------------------------------------------------------------------------
@lru_cache(maxsize=512)
def _introspect(path: str) -> dict[str, Table]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    tables: dict[str, Table] = {}
    names = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    for n in names:
        cols = [Column(r[1], (r[2] or "TEXT").upper(), bool(r[5])) for r in con.execute(f'PRAGMA table_info("{n}")')]
        fks = [ForeignKey(n, r[3], r[2], r[4] or "") for r in con.execute(f'PRAGMA foreign_key_list("{n}")')]
        try:
            cnt = con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]
        except sqlite3.Error:
            cnt = 0
        tables[n] = Table(n, cols, cnt, fks)
    con.close()
    return tables


@lru_cache(maxsize=20000)
def _sample_values(path: str, table: str, column: str, k: int) -> list[Any]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    try:
        rows = con.execute(
            f'SELECT "{column}", COUNT(*) c FROM "{table}" WHERE "{column}" IS NOT NULL AND TRIM("{column}") != \'\' '
            f'GROUP BY "{column}" ORDER BY c DESC LIMIT {k}').fetchall()
        return [r[0] for r in rows]
    except sqlite3.Error:
        return []
    finally:
        con.close()


def _fmt(v: Any) -> str:
    if isinstance(v, str):
        v = v if len(v) <= 40 else v[:37] + "..."
        return "'" + v.replace("'", "''") + "'"
    return str(v)


# --------------------------------------------------------------------------------------
# Execution-accuracy comparison
# --------------------------------------------------------------------------------------
def _norm_val(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isnan(f):
            return "nan"
        return round(f, 4) if not f.is_integer() else int(f)
    if isinstance(v, bytes):
        return v.decode(errors="ignore")
    if isinstance(v, str):
        s = v.strip()
        try:
            f = float(s)
            return round(f, 4) if not f.is_integer() else int(f)
        except ValueError:
            return s
    return v


def results_match(gold: list[tuple], pred: list[tuple], order_matters: bool = False, max_perm_cols: int = 6) -> bool:
    """Spider-style execution match: same multiset of rows (or same sequence when ORDER BY matters),
    allowing the predicted columns to be a permutation of the gold columns."""
    g = [tuple(_norm_val(v) for v in r) for r in gold]
    p = [tuple(_norm_val(v) for v in r) for r in pred]
    if len(g) != len(p):
        return False
    if not g:
        return True
    if len(g[0]) != len(p[0]):
        return False

    def same(pp: list[tuple]) -> bool:
        return pp == g if order_matters else Counter(pp) == Counter(g)

    if same(p):
        return True
    width = len(g[0])
    if width > max_perm_cols:
        return False
    for perm in itertools.permutations(range(width)):
        if perm == tuple(range(width)):
            continue
        if same([tuple(r[i] for i in perm) for r in p]):
            return True
    return False


def db_exists(db_id: str) -> bool:
    return any((Path(r) / db_id / f"{db_id}.sqlite").exists() for r in DB_ROOTS)


def list_databases(db_root: Path | str = DEFAULT_DB_ROOT) -> list[str]:
    root = Path(db_root)
    return sorted(d.name for d in root.iterdir() if (d / f"{d.name}.sqlite").exists())
