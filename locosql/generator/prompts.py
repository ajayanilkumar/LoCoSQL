"""Prompt rendering. The text lives in ``templates/*.md`` (``string.Template`` syntax: ``$name``, ``$$`` = $).

    system.md   persona (sent as the system message)
    guide.md    turn types, tool outputs, result references, language and SQL rules
    example.md  one-shot session in the same format as the history block
    chunk.md    "write the next N planned turns"  -> schemas.ChunkDraft
    repair.md   "fix this turn; the verifier said X" -> schemas.TurnFix
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

from .schemas import ChunkDraft, TurnDraft, TurnFix, field_list
from .skeleton import Skeleton, TurnSpec

TEMPLATE_DIR = Path(__file__).parent / "templates"


@lru_cache(maxsize=None)
def template(name: str) -> Template:
    return Template((TEMPLATE_DIR / f"{name}.md").read_text())


def _static(name: str) -> str:
    """A template without placeholders (only ``$$`` escapes)."""
    return template(name).substitute()


def system() -> str:
    return _static("system").strip()


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
def describe_spec(s: TurnSpec, sk: Skeleton) -> str:
    if s.type == "chitchat":
        return f"[{s.index}] chitchat"
    th = sk.threads[s.thread]
    parts = [f"[{s.index}] {s.type}", f"thread {s.thread} (tables: {', '.join(th.tables)})"]
    if s.type == "return" and s.return_to_turn is not None:
        parts.append(f"restore turn {s.return_to_turn}")
    if s.op == "join" and th.join_on:
        parts.append(f"op: bring in {th.tables[1]} via JOIN ON {th.join_on}")
    elif s.op == "result_ref" and s.ref_turn is not None:
        parts.append(f"op: result_ref -> point at one value shown in the RESULT of [{s.ref_turn}] without naming it, "
                     "and filter on that exact value")
    elif s.op:
        parts.append(f"op: {s.op}")
    parts.append("elliptical: yes" if s.elliptical else "elliptical: no")
    return " | ".join(parts)


def format_history(turns: list[dict], full_results: int = 12, keep_full: set[int] | frozenset = frozenset()) -> str:
    """Conversation with tool outputs. The last ``full_results`` SQL turns (and turns in ``keep_full``) show
    their result rows; older results are shortened to their header line to bound prompt length."""
    sql_idx = [t["turn_index"] for t in turns if t.get("output") is not None]
    recent = set(sql_idx[-full_results:]) | set(keep_full)
    out = []
    for t in turns:
        thread = f" | thread {t['thread']}" if t.get("thread") is not None else ""
        out.append(f"[{t['turn_index']}] {t['turn_type']}{thread} | USER: {t['user_query']}")
        if t.get("sql_query"):
            out.append(f"    SQL: {t['sql_query']}")
        if t.get("output") is not None:
            text = t["output"].render()
            out.append("    " + (text if t["turn_index"] in recent else text.split("\n", 1)[0]))
    return "\n".join(out) if out else "(conversation starts here)"


def format_threads(sk: Skeleton) -> str:
    return "\n".join(f"- thread {i}: tables {', '.join(t.tables)}" + (f" (join: {t.join_on})" if t.join_on else "")
                     for i, t in enumerate(sk.threads))


def _fields(model) -> str:
    return field_list(model)


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------
def chunk_prompt(*, sk: Skeleton, schema_text: str, filters_text: str, history: list[dict], chunk: list[TurnSpec],
                 conditioned_text: str, full_results: int = 12) -> str:
    keep = {s.ref_turn for s in chunk if s.ref_turn is not None} | \
           {s.return_to_turn for s in chunk if s.return_to_turn is not None}
    return template("chunk").substitute(
        guide=_static("guide"), example=_static("example"), db_id=sk.db_id, schema=schema_text,
        filters=filters_text, threads=format_threads(sk),
        history=format_history(history, full_results, keep), conditioned=conditioned_text or "  (no thread has a query yet)",
        n=len(chunk), plan="\n".join(describe_spec(s, sk) for s in chunk),
        indices=[s.index for s in chunk], fields=_fields(TurnDraft),
    )


def repair_prompt(*, sk: Skeleton, schema_text: str, history: list[dict], spec: TurnSpec, turn: dict, code: str,
                  problem: str, observed: str, conditioned_text: str, full_results: int = 12) -> str:
    keep = {x for x in (spec.ref_turn, spec.return_to_turn) if x is not None}
    style = ("elliptical (relying on the conversation, not restating inherited values)" if spec.elliptical
             else "explicit")
    return template("repair").substitute(
        guide=_static("guide"), db_id=sk.db_id, schema=schema_text,
        history=format_history(history, full_results, keep), plan=describe_spec(spec, sk),
        user_query=turn["user_query"], sql_query=turn["sql_query"], observed=observed, code=code, problem=problem,
        conditioned=conditioned_text or "  (none)", style=style, fields=_fields(TurnFix),
    )


__all__ = ["system", "chunk_prompt", "repair_prompt", "describe_spec", "format_history", "ChunkDraft", "TurnFix"]
