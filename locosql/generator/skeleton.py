"""Session skeletons: the turn-by-turn plan of a conversation, built in code before any LLM call.

Planning the discourse structure programmatically (threads, topic returns, chitchat, overrides,
elliptical turns) gives exact turn-type labels and controllable difficulty: the LLM only has to
realize each planned turn as an utterance plus SQL.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from ..db import Database
from ..catalog import table_similarity
from .grounding import profile_table

TURN_TYPES = ("new_thread", "refine", "override", "drop", "return", "chitchat")
SQL_OPS = ("filter", "filter", "filter", "projection", "aggregate", "group_by", "order_limit", "having",
           "distinct", "subquery")


@dataclass
class Dials:
    """Difficulty controls (all sampled per conversation unless fixed)."""
    num_turns: int = 30
    num_threads: int | None = None       # default: depends on num_turns
    num_returns: int | None = None       # default: depends on num_turns
    chitchat_rate: float = 0.1
    ellipsis_rate: float = 0.55
    override_rate: float = 0.12          # "actually make that 2019 instead"
    drop_rate: float = 0.06              # "remove the year filter"
    join_rate: float = 0.5               # probability a thread brings in an FK-joined table
    tool_ref_rate: float = 0.12          # refine turns that ask about something seen in an earlier result
    return_tool_ref_rate: float = 0.3    # return turns that do so (the source is then usually far back)
    list_rate: float = 0.12              # refine turns that list individual records (large tool outputs)
    min_return_distance: int = 8
    thread_similarity: float = 0.7       # how often interleaved threads use related tables (data/catalog)

    def resolved(self) -> "Dials":
        d = Dials(**asdict(self))
        if d.num_threads is None:  # long sessions revisit topics rather than adding many tables
            d.num_threads = {20: 2, 30: 3, 40: 3, 50: 4}.get(d.num_turns, min(5, max(2, d.num_turns // 12)))
        if d.num_returns is None:
            d.num_returns = {20: 1, 30: 2, 40: 3, 50: 3}.get(d.num_turns, max(1, d.num_turns // 12))
        return d


@dataclass
class ThreadPlan:
    tables: list[str]          # primary table first; optional FK partner second
    join_on: str | None = None


@dataclass
class TurnSpec:
    index: int
    type: str
    thread: int | None = None
    elliptical: bool = False
    op: str | None = None
    return_to_turn: int | None = None
    ref: Any = None                      # tool_output_ref: references.RefTarget, chosen during generation
    note: str = ""


@dataclass
class Skeleton:
    db_id: str
    dials: Dials
    threads: list[ThreadPlan]
    turns: list[TurnSpec] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"db_id": self.db_id, "dials": asdict(self.dials), "threads": [asdict(t) for t in self.threads],
                "turns": [{k: v for k, v in asdict(t).items() if k != "ref"} for t in self.turns]}


# --------------------------------------------------------------------------------------
def analytic_columns(db: Database, table: str) -> int:
    """Columns an analyst can explore: measures, dates, categories or names (not keys), with >= 2 values."""
    return sum(1 for p in profile_table(db, table)
               if p.role in ("numeric", "date", "categorical", "text") and p.n_distinct >= 2)


def usable_tables(db: Database, min_rows: int = 15, min_cols: int = 3, min_analytic: int = 2) -> list[str]:
    """Thread anchors: big enough to explore and not a pure key/junction table."""
    return [n for n, t in db.tables.items() if t.row_count >= min_rows and len(t.columns) >= min_cols
            and analytic_columns(db, n) >= min_analytic]


def eligible(db: Database, num_threads: int) -> bool:
    return len(usable_tables(db)) >= num_threads


def _next_anchor(order: list[str], used: set[str], anchors: list[str], sim: dict, rng: random.Random,
                 similarity: float) -> str | None:
    """Next thread anchor. With probability ``similarity`` it is drawn in proportion to its catalog similarity
    to the anchors so far (related topics, overlapping columns); otherwise the next table in size order."""
    free = [t for t in order if t not in used]
    if not free:
        return None
    if anchors and sim and rng.random() < similarity:
        score = [sum(sim.get((t, a), 0.0) for a in anchors) / len(anchors) for t in free]
        return rng.choices(free, weights=[math.exp(x / 0.15) for x in score])[0]
    return free[0]


def _plan_threads(db: Database, rng: random.Random, n: int, join_rate: float,
                  similarity: float = 0.0) -> list[ThreadPlan]:
    usable = usable_tables(db)
    rng.shuffle(usable)
    # prefer bigger tables as thread anchors
    usable.sort(key=lambda t: -min(db.tables[t].row_count, 200) * rng.random())
    sim = table_similarity(db.db_id) if similarity > 0 else {}
    used: set[str] = set()
    plans: list[ThreadPlan] = []
    while len(plans) < n:
        t = _next_anchor(usable, used, [p.tables[0] for p in plans], sim, rng, similarity)
        if t is None:
            break
        used.add(t)
        plan = ThreadPlan([t])
        if rng.random() < join_rate:
            fks = [(fk.ref_table, f"{t}.{fk.column} = {fk.ref_table}.{fk.ref_column}") for fk in db.tables[t].fks]
            fks += [(o, f"{o}.{fk.column} = {t}.{fk.ref_column}") for o, ot in db.tables.items()
                    for fk in ot.fks if fk.ref_table.lower() == t.lower()]
            fks = [(p, on) for p, on in fks if p in db.tables and p not in used and p != t]
            # a partner must not be another thread's anchor-to-be; keep it only if spare tables remain
            if fks and len(usable) - len(used) - 1 >= n - len(plans) - 1:
                p, on = rng.choice(fks)
                used.add(p)
                plan.tables.append(p)
                plan.join_on = on
        plans.append(plan)
    return plans


def plan_session(db: Database, rng: random.Random, dials: Dials) -> Skeleton:
    d = dials.resolved()
    threads = _plan_threads(db, rng, d.num_threads, d.join_rate, d.thread_similarity)
    k = len(threads)
    n_chit = max(1, round(d.num_turns * d.chitchat_rate))
    n_sql = d.num_turns - n_chit
    n_returns = d.num_returns if k >= 2 else 0

    # ---- segment schedule: first visits in order, returns interleaved after >= 2 threads seen ------
    first = list(range(k))
    schedule: list[tuple[int, bool]] = [(first.pop(0), False)]
    returns_left = n_returns
    while first or returns_left:
        visited = sorted({t for t, _ in schedule})
        can_return = returns_left > 0 and len(visited) >= 2
        if first and (not can_return or rng.random() < 0.6):
            schedule.append((first.pop(0), False))
        elif can_return:
            recent = {t for t, _ in schedule[-2:]}
            options = [t for t in visited if t not in recent] or [t for t in visited if t != schedule[-1][0]]
            schedule.append((rng.choice(options), True))
            returns_left -= 1
        else:
            break

    # ---- segment lengths: returns 2-5 turns, first visits share the rest -------------------
    ret_lens = [rng.randint(2, 5) for s in schedule if s[1]]
    n_first = sum(1 for s in schedule if not s[1])
    remaining = n_sql - sum(ret_lens)
    while remaining < 4 * n_first and any(x > 2 for x in ret_lens):
        i = max(range(len(ret_lens)), key=lambda i: ret_lens[i])
        ret_lens[i] -= 1
        remaining += 1
    base = [remaining // n_first] * n_first
    for i in range(remaining - sum(base)):
        base[i % n_first] += 1
    lens_iter_first, lens_iter_ret = iter(base), iter(ret_lens)

    sql_specs: list[TurnSpec] = []
    segments: list[tuple[int, list[TurnSpec]]] = []  # (thread, specs)
    for thread, is_ret in schedule:
        length = next(lens_iter_ret) if is_ret else next(lens_iter_first)
        seg: list[TurnSpec] = []
        join_turn = rng.randint(1, max(1, length - 1)) if (not is_ret and len(threads[thread].tables) > 1) else -1
        filters = 1  # constraints available to override/drop (a new thread or return usually starts with one)
        for j in range(length):
            if j == 0:
                typ = "return" if is_ret else "new_thread"
                ell = rng.random() < (0.75 if is_ret else 0.0)
                op = None
            else:
                r = rng.random()
                prev_edit = seg[-1].type in ("override", "drop")
                if j == join_turn:
                    typ = "refine"
                elif r < d.override_rate and filters >= 1 and not prev_edit:
                    typ = "override"
                elif r < d.override_rate + d.drop_rate and filters >= 2 and not prev_edit:
                    typ, filters = "drop", filters - 1
                else:
                    typ = "refine"
                ell = rng.random() < d.ellipsis_rate
                op = "join" if (j == join_turn and typ == "refine") else (
                    None if typ != "refine" else rng.choice(SQL_OPS))
                if typ == "refine" and op != "join":
                    r2 = rng.random()
                    if r2 < d.tool_ref_rate:
                        op = "tool_output_ref"  # asks about a row seen in an earlier result
                    elif r2 < d.tool_ref_rate + d.list_rate:
                        op = "list"             # show the individual records
                if op in ("filter", "having", "tool_output_ref"):
                    filters += 1
            spec = TurnSpec(index=-1, type=typ, thread=thread, elliptical=ell, op=op)
            if typ == "return":
                spec.note = "restore_from_segment"
                if rng.random() < d.return_tool_ref_rate:
                    spec.op = "tool_output_ref"
            seg.append(spec)
        segments.append((thread, seg))
        sql_specs.extend(seg)

    # ---- chitchat insertion -----------------------------------------------------------
    total = n_sql + n_chit
    chit_pos = set()
    candidates = list(range(2, total))
    rng.shuffle(candidates)
    for p in candidates:
        if len(chit_pos) == n_chit:
            break
        if p - 1 not in chit_pos and p + 1 not in chit_pos:
            chit_pos.add(p)
    turns: list[TurnSpec] = []
    it = iter(sql_specs)
    for i in range(total):
        spec = TurnSpec(index=i, type="chitchat") if i in chit_pos else next(it)
        spec.index = i
        turns.append(spec)

    # ---- resolve return targets: a turn in the second half of the thread's previous segment ----
    last_seg_of: dict[int, list[TurnSpec]] = {}
    for thread, seg in segments:
        if seg[0].type == "return":
            prev = last_seg_of.get(thread)
            if prev:
                half = prev[len(prev) // 2:]
                target = half[-1] if rng.random() < 0.6 else rng.choice(half)
                seg[0].return_to_turn = target.index
                seg[0].note = ""
        last_seg_of[thread] = seg

    return Skeleton(db.db_id, d, threads, turns)
