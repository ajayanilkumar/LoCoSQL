"""Canonical SQL atoms.

An *atom* is one schema-qualified, normalized unit of query state, written ``kind:text``:

    table:sales                      base table in scope
    select:avg(sales.amount)         projected expression (aliases dropped; ``select:*`` for star)
    distinct                         SELECT DISTINCT
    where:sales.region = 'west'      one top-level conjunct of WHERE   (filter)
    having:count(*) > 2              one top-level conjunct of HAVING  (filter)
    join:employees.id = sales.emp_id one equi-join condition (sides sorted)
    group:sales.category
    order:sales.amount desc
    limit:5
    setop:union                      UNION / INTERSECT / EXCEPT

Atoms are derived deterministically from SQL with sqlglot, so the same definition applies to
LoCoSQL, SParC, CoSQL, MMSQL, ... and to model predictions. Identifiers and string literals are
lower-cased; table aliases (``T1``) are resolved to table names; unqualified columns are resolved
against the schema when one is given.
"""

from __future__ import annotations

import re
from functools import lru_cache

import sqlglot
from sqlglot import exp

FILTER_KINDS = frozenset({"where", "having"})
CONSTRAINT_KINDS = frozenset({"where", "having", "join", "group", "order", "limit", "distinct", "setop"})
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DQ = re.compile(r'"([^"]*)"')
_WS = re.compile(r"\s+")

Schema = dict[str, list[str]]  # {table_lower: [column_lower, ...]}


def kind(atom: str) -> str:
    return atom.split(":", 1)[0]


def is_filter(atom: str) -> bool:
    return kind(atom) in FILTER_KINDS


def literals(atom: str) -> list[str]:
    """String and numeric literals in an atom (used for restatement checks)."""
    body = atom.split(":", 1)[-1]
    strs = re.findall(r"'((?:[^']|'')*)'", body)
    nums = re.findall(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])", re.sub(r"'((?:[^']|'')*)'", "", body))
    return [s.replace("''", "'") for s in strs] + nums


def columns(atom: str) -> list[str]:
    """Qualified columns ``table.col`` mentioned in an atom."""
    body = re.sub(r"'((?:[^']|'')*)'", "", atom.split(":", 1)[-1])
    return re.findall(r"\b([a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*)\b", body)


# --------------------------------------------------------------------------------------
def _fix_double_quotes(sql: str, schema: Schema | None) -> str:
    """SQLite treats "x" as a string when it is not an identifier (SParC/CoSQL rely on this)."""
    idents = {t for t in schema} | {c for cols in schema.values() for c in cols} if schema else None

    def repl(m: re.Match) -> str:
        s = m.group(1)
        is_ident = (s.lower() in idents) if idents is not None else bool(_IDENT.match(s))
        return m.group(0) if is_ident else "'" + s.replace("'", "''") + "'"

    sql = _DQ.sub(repl, sql)
    # Spider/SParC/CoSQL gold SQL is tokenized: "! =", "> =", "< =" -> "!=", ">=", "<="
    return re.sub(r"([!<>])\s+=", r"\1=", sql)


def _norm_literals(node: exp.Expression) -> None:
    for lit in node.find_all(exp.Literal):
        if lit.is_string:
            lit.set("this", lit.this.strip().lower())
        else:
            try:
                f = float(lit.this)
                lit.set("this", str(int(f)) if f.is_integer() else repr(f))
            except ValueError:
                pass


class _Scope:
    def __init__(self, select: exp.Select, schema: Schema | None):
        self.schema = schema or {}
        self.alias: dict[str, str] = {}
        self.tables: list[str] = []
        sources = []
        if select.args.get("from_") is not None:
            sources.append(select.args["from_"].this)
        sources += [j.this for j in select.args.get("joins") or []]
        for src in sources:
            if isinstance(src, exp.Table):
                name = src.name.lower()
                self.tables.append(name)
                self.alias[(src.alias or src.name).lower()] = name
        self.select_aliases = {e.alias.lower(): e.this for e in select.expressions if isinstance(e, exp.Alias)}

    def resolve(self, col: exp.Column) -> str:
        t = (col.table or "").lower()
        if t:
            return self.alias.get(t, t)
        name = col.name.lower()
        hits = [tb for tb in self.tables if name in self.schema.get(tb, [])]
        if hits:
            return hits[0]
        return self.tables[0] if len(self.tables) == 1 else ""


def _render(node: exp.Expression, scope: _Scope, schema: Schema | None) -> str:
    node = node.copy()
    # Replace nested queries by their canonical form first (they have their own scope).
    outermost = [s for s in node.find_all(exp.Select)
                 if s is not node and s.find_ancestor(exp.Select) in (None, node)]
    for sub in outermost:  # deeper selects are canonicalized recursively by atomize_expression
        canon = " ".join(sorted(atomize_expression(sub, schema)))
        sub.replace(exp.Var(this=f"subquery[{canon}]"))
    for col in list(node.find_all(exp.Column)):
        name = col.name.lower()
        if (not col.table and name in scope.select_aliases
                and not any(name in scope.schema.get(t, []) for t in scope.tables)):
            # ORDER BY / HAVING may reference a projection alias: substitute the aliased expression
            rendered = _render(scope.select_aliases[name], scope, schema)
            if col is node:
                return rendered
            col.replace(exp.Var(this=rendered))
            continue
        tbl = scope.resolve(col)
        col.set("db", None)
        col.set("catalog", None)
        col.set("table", exp.to_identifier(tbl) if tbl else None)
        col.set("this", exp.to_identifier(col.name.lower()))
    _norm_literals(node)
    if isinstance(node, exp.Alias):
        node = node.this
    return _WS.sub(" ", node.sql(dialect="sqlite").lower()).strip()


def _conjuncts(e: exp.Expression) -> list[exp.Expression]:
    e = e.unnest() if isinstance(e, exp.Paren) else e
    if isinstance(e, exp.And):
        return [c for part in e.flatten() for c in _conjuncts(part)]
    return [e]


def _canon_pred(p: exp.Expression) -> exp.Expression:
    """Put literals on the right of a comparison (``5 < x`` -> ``x > 5``)."""
    flip = {exp.GT: exp.LT, exp.LT: exp.GT, exp.GTE: exp.LTE, exp.LTE: exp.GTE, exp.EQ: exp.EQ, exp.NEQ: exp.NEQ}
    if type(p) in flip and isinstance(p.left, exp.Literal) and not isinstance(p.right, exp.Literal):
        return flip[type(p)](this=p.right.copy(), expression=p.left.copy())
    return p


def atomize_expression(e: exp.Expression, schema: Schema | None = None) -> set[str]:
    if isinstance(e, exp.Subquery):
        e = e.this
    if isinstance(e, (exp.Union, exp.Intersect, exp.Except)):
        op = {exp.Union: "union", exp.Intersect: "intersect", exp.Except: "except"}[type(e)]
        return atomize_expression(e.left, schema) | atomize_expression(e.right, schema) | {f"setop:{op}"}
    if not isinstance(e, exp.Select):
        return set()
    scope = _Scope(e, schema)
    atoms: set[str] = {f"table:{t}" for t in scope.tables}
    frm = e.args.get("from_")
    for src in ([frm.this] if frm is not None else []) + [j.this for j in e.args.get("joins") or []]:
        if isinstance(src, exp.Subquery):
            atoms |= atomize_expression(src.this, schema)
    for proj in e.expressions:
        target = proj.this if isinstance(proj, exp.Alias) else proj
        atoms.add("select:*" if isinstance(target, exp.Star) else f"select:{_render(proj, scope, schema)}")
    if e.args.get("distinct"):
        atoms.add("distinct")
    if e.args.get("where") is not None:
        atoms |= {f"where:{_render(_canon_pred(c), scope, schema)}" for c in _conjuncts(e.args['where'].this)}
    for j in e.args.get("joins") or []:
        if j.args.get("on") is not None:
            for c in _conjuncts(j.args["on"]):
                if isinstance(c, exp.EQ):
                    a, b = sorted([_render(c.left, scope, schema), _render(c.right, scope, schema)])
                    atoms.add(f"join:{a} = {b}")
                else:
                    atoms.add(f"join:{_render(c, scope, schema)}")
    if e.args.get("group") is not None:
        atoms |= {f"group:{_render(g, scope, schema)}" for g in e.args["group"].expressions}
    if e.args.get("having") is not None:
        atoms |= {f"having:{_render(_canon_pred(c), scope, schema)}" for c in _conjuncts(e.args['having'].this)}
    if e.args.get("order") is not None:
        for o in e.args["order"].expressions:
            direction = "desc" if o.args.get("desc") else "asc"
            atoms.add(f"order:{_render(o.this, scope, schema)} {direction}")
    if e.args.get("limit") is not None:
        lim = e.args["limit"].expression
        atoms.add(f"limit:{lim.sql().lower() if lim is not None else ''}")
    return atoms


@lru_cache(maxsize=200_000)
def _atomize_cached(sql: str, schema_key: tuple | None) -> frozenset[str] | None:
    schema = {t: list(c) for t, c in schema_key} if schema_key else None
    try:
        tree = sqlglot.parse_one(_fix_double_quotes(sql.strip().rstrip(";"), schema), read="sqlite")
    except Exception:  # noqa: BLE001 - sqlglot raises ParseError/TokenError/etc.
        return None
    try:
        return frozenset(atomize_expression(tree, schema))
    except Exception:  # noqa: BLE001
        return None


def atomize(sql: str | None, schema: Schema | None = None) -> set[str] | None:
    """Atoms of a SQL query, or ``None`` if it does not parse. Empty/None SQL -> empty set."""
    if not sql or not sql.strip():
        return set()
    key = tuple(sorted((t, tuple(c)) for t, c in schema.items())) if schema else None
    out = _atomize_cached(sql, key)
    return set(out) if out is not None else None
