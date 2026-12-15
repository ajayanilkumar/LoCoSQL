"""Context strategies: what a Text-to-SQL model sees about the conversation before turn t.

Each strategy turns the history (earlier utterances + the SQL the system produced for them, and with
``--results`` the tool output each query returned) into a context block. Stateful strategies (recursive summary) also update their memory after each turn,
and expose it so summary-constraint recall can be measured.

Names (``--strategy``):
    none            current utterance only
    full            entire history
    window-K        last K turns (e.g. window-2, window-4, window-8)
    rsum            recursive summary memory (Wang et al., 2023) + the last turn verbatim
    bm25-K          K most relevant earlier turns (BM25 on utterances+SQL) + the last turn
    rewrite         rewrite the utterance into a self-contained question from full history (CQR-style),
                    then parse it with no history
    oracle          gold required context (canonical atoms that the turn inherits), no history: an upper
                    bound that removes the memory problem
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from ..llm import LLM

SUMMARY_PROMPT = """You maintain the running memory of a data-analysis session between an analyst and a SQL \
assistant. The memory will be the ONLY record of the conversation available later, so it must preserve \
everything needed to continue the analysis: for every line of analysis (topic), the tables involved and \
every constraint currently in effect (filters with their exact values, joins, groupings, aggregates, \
sorting, limits), plus which topic is currently active. Also keep the specific values from results that the analyst may come back to (names of top/bottom/outlier items, notable categories). Drop small talk. Keep it under {max_words} words.

Current memory:
{memory}

New exchange:
USER: {utterance}
SQL: {sql}{result}

Return the updated memory only."""

REWRITE_PROMPT = """Rewrite the analyst's latest request into a single self-contained question that can be \
understood without the conversation: resolve every pronoun and ellipsis and restate every constraint \
(table, filters with exact values, grouping, sorting, limit) that is still in effect. If the latest message \
is small talk that requests no data, return it unchanged.

Conversation so far:
{history}

Latest request: {utterance}

Return only the rewritten question."""


@dataclass
class Turn:
    utterance: str
    sql: str  # system SQL ("" if none)
    result: str = ""  # rendered tool output (only with --results)


def render_turns(turns: list[tuple[int, Turn]]) -> str:
    out = []
    for i, t in turns:
        out.append(f"[{i}] USER: {t.utterance}")
        out.append(f"    SQL: {t.sql}" if t.sql else "    (no SQL)")
        if t.result:
            out.append("    " + t.result)
    return "\n".join(out)


_TOK = re.compile(r"[a-z0-9_]+")


@dataclass
class Strategy:
    name: str
    llm: LLM | None = None          # needed by rsum / rewrite
    k: int = 0
    max_words: int = 250
    history: list[Turn] = field(default_factory=list)
    memory: str = ""

    @staticmethod
    def make(name: str, llm: LLM | None = None) -> "Strategy":
        base, _, k = name.partition("-")
        s = Strategy(name=name, llm=llm, k=int(k) if k else 0)
        if base not in {"none", "full", "window", "rsum", "bm25", "rewrite", "oracle"}:
            raise ValueError(f"unknown strategy {name}")
        if base in ("rsum", "rewrite") and llm is None:
            raise ValueError(f"{name} needs an LLM")
        return s

    @property
    def base(self) -> str:
        return self.name.split("-")[0]

    # ------------------------------------------------------------------------------
    def context(self, utterance: str, oracle_atoms: list[str] | None = None) -> tuple[str, str]:
        """Return (context block, utterance to parse) for the next turn."""
        idx = list(enumerate(self.history))
        b = self.base
        if b == "none" or not idx:
            ctx = ""
        elif b == "full":
            ctx = render_turns(idx)
        elif b == "window":
            ctx = render_turns(idx[-self.k:])
        elif b == "rsum":
            ctx = f"Session memory:\n{self.memory or '(empty)'}\n\nLast exchange:\n{render_turns(idx[-1:])}"
        elif b == "bm25":
            docs = [_TOK.findall(f"{t.utterance} {t.sql} {t.result}".lower()) for _, t in idx[:-1]]
            picked = []
            if docs:
                scores = BM25Okapi(docs).get_scores(_TOK.findall(utterance.lower()))
                top = sorted(range(len(docs)), key=lambda i: -scores[i])[: self.k]
                picked = [idx[i] for i in sorted(top)]
            ctx = render_turns(picked + idx[-1:])
        elif b == "rewrite":
            rewritten = self.llm.generate(REWRITE_PROMPT.format(history=render_turns(idx), utterance=utterance),
                                          temperature=0, max_tokens=4000).text.strip()
            return "", rewritten or utterance
        elif b == "oracle":
            ctx = ("Constraints from earlier in the conversation that still apply to this request:\n"
                   + ("\n".join(f"- {a}" for a in oracle_atoms) if oracle_atoms else "- (none)"))
        else:
            raise AssertionError(b)
        return ctx, utterance

    def update(self, utterance: str, sql: str, result: str = "") -> None:
        self.history.append(Turn(utterance, sql, result))
        if self.base == "rsum":
            self.memory = self.llm.generate(
                SUMMARY_PROMPT.format(max_words=self.max_words, memory=self.memory or "(empty)",
                                      utterance=utterance, sql=sql or "(no SQL)",
                                      result=f"\n{result}" if result else ""),
                temperature=0, max_tokens=4000).text.strip()
