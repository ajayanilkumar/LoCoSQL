"""Turn-level conversational state analysis, computed the same way for every dataset.

Given the gold SQL of each turn (``None`` for non-SQL turns such as chitchat), we derive:

* **state atoms** ``S_t``: canonical atoms of the turn's SQL (see :mod:`locosql.atoms`).
* **inherited atoms**: non-table atoms of ``S_t`` that already occurred in an earlier turn's state.
* **origin** of an inherited atom ``a``: the first turn of the most recent uninterrupted run of SQL turns
  whose state contains ``a`` (non-SQL turns do not break a run). This approximates the turn where the
  user last introduced ``a``.
* **dependency distance** ``t - origin``: how far back in the dialogue (in turns, chitchat included)
  the information needed for ``a`` was given.
* **restated**: the atom's literals (or, for literal-free atoms, its column names) appear in the current
  utterance, so the turn does not depend on context for it.
* **required context** ``R_t``: inherited and not restated. A turn is *context-dependent* iff ``R_t`` ≠ ∅.
* **threads**: maximal runs of SQL turns over overlapping table sets. A turn whose tables are disjoint
  from the previous SQL turn starts a new thread (*topic switch*), or re-enters an earlier thread
  (*topic return*) if its tables overlap a thread seen before the previous one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .atoms import Schema, atomize, columns, kind, literals

# Atoms that are shared trivially and say nothing about conversational dependence.
TRIVIAL = frozenset({"select:*", "distinct"})


@dataclass
class TurnState:
    index: int
    is_sql: bool
    atoms: set[str] = field(default_factory=set)
    parsed: bool = True
    tables: frozenset[str] = frozenset()
    inherited: dict[str, int] = field(default_factory=dict)   # atom -> origin turn
    required: dict[str, int] = field(default_factory=dict)    # atom -> origin turn
    lookback: int = 0                                          # t - most recent earlier turn holding any required atom
    thread: int = -1
    switch: bool = False
    is_return: bool = False
    return_distance: int = 0                                   # t - last turn of the re-entered thread

    @property
    def context_dependent(self) -> bool:
        return bool(self.required)

    @property
    def distances(self) -> list[int]:
        return [self.index - o for o in self.required.values()]

    @property
    def max_distance(self) -> int:
        return max(self.distances, default=0)

    @property
    def filters_required(self) -> list[str]:
        return [a for a in self.required if kind(a) in ("where", "having")]


_WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    return w[:5]


def restated(atom: str, utterance: str) -> bool:
    """Heuristic: is the information in ``atom`` explicitly present in the utterance?"""
    u = utterance.lower()
    lits = literals(atom)
    if lits:
        return all(lit.lower().strip() in u for lit in lits if lit.strip())
    words = {_stem(w) for w in _WORD.findall(u)}
    cols = columns(atom)
    if not cols:
        return False
    for c in cols:
        toks = [t for t in re.split(r"[_.]", c.split(".")[-1]) if len(t) >= 3]
        if toks and all(_stem(t) in words for t in toks):
            return True
    return False


def analyze(utterances: list[str], sqls: list[str | None], schema: Schema | None = None) -> list[TurnState]:
    """Analyze one dialogue. ``sqls[t] is None`` marks a non-SQL turn (chitchat, clarification...)."""
    states: list[TurnState] = []
    history: list[TurnState] = []  # SQL turns only
    threads: list[dict] = []       # {"tables": set, "last": turn}
    for t, (utt, sql) in enumerate(zip(utterances, sqls)):
        if sql is None or not str(sql).strip():
            states.append(TurnState(t, is_sql=False))
            continue
        atoms = atomize(sql, schema)
        st = TurnState(t, is_sql=True, atoms=atoms or set(), parsed=atoms is not None)
        st.tables = frozenset(a[6:] for a in st.atoms if a.startswith("table:"))

        # ---- inheritance + origin ---------------------------------------------------
        for a in st.atoms:
            if kind(a) == "table" or a in TRIVIAL:
                continue
            idx = [i for i, h in enumerate(history) if a in h.atoms]
            if not idx:
                continue
            j = idx[-1]
            while j - 1 >= 0 and a in history[j - 1].atoms:
                j -= 1
            st.inherited[a] = history[j].index
            if not restated(a, utt):
                st.required[a] = history[j].index
        if st.required:
            last_hold = max(h.index for h in history if any(a in h.atoms for a in st.required))
            st.lookback = t - last_hold

        # ---- threads ----------------------------------------------------------------
        prev = history[-1] if history else None
        if prev is None:
            threads.append({"tables": set(st.tables), "last": t})
            st.thread = 0
        elif st.tables & prev.tables or not st.tables:
            st.thread = prev.thread
            threads[st.thread]["tables"] |= st.tables
            threads[st.thread]["last"] = t
        else:
            st.switch = True
            earlier = [k for k, th in enumerate(threads) if k != prev.thread and th["tables"] & st.tables]
            if earlier:
                k = max(earlier, key=lambda k: threads[k]["last"])
                st.is_return, st.thread = True, k
                st.return_distance = t - threads[k]["last"]
                threads[k]["tables"] |= st.tables
                threads[k]["last"] = t
            else:
                threads.append({"tables": set(st.tables), "last": t})
                st.thread = len(threads) - 1
        states.append(st)
        history.append(st)
    return states
