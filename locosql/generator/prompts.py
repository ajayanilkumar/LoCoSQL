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

from ..catalog import context_block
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
    elif s.op == "tool_output_ref" and s.ref is not None:
        parts.append(describe_ref(s.ref))
    elif s.op == "list":
        parts.append("op: list the individual matching records with several descriptive columns (no aggregation)")
    elif s.op:
        parts.append(f"op: {s.op}")
    parts.append("elliptical: yes" if s.elliptical else "elliptical: no")
    return " | ".join(parts)


def describe_ref(r) -> str:
    """The dynamic injection for a tool_output_ref turn (target chosen by references.pick_target)."""
    where = "a different topic" if r.cross_thread else "this topic"
    how = (f"DESCRIPTIVE: refer to it by what made it memorable ({r.descriptor}) in your own words, WITHOUT "
           f"naming {r.value!r}; never by its position in the list" if r.style == "descriptive" else
           f"NAMED: mention {r.value!r} naturally as something noticed in that result; never by its position")
    return (f"op: tool_output_ref -> the analyst wants to know more about something they saw in the RESULT of "
            f"[{r.origin_turn}] ({r.distance} turns ago, {where}): the row {r.row_text}, which {r.descriptor}. "
            f"{how}. The SQL continues this thread's query and filters on {r.filter_display}")


def format_history(turns: list[dict], full_results: int = 12, keep_full: set[int] | frozenset = frozenset(),
                   preview_rows: int = 5) -> str:
    """Conversation with tool outputs, compact for the generator: the last ``full_results`` SQL turns (and
    turns in ``keep_full``) show ``preview_rows`` rows; older results only their header line. (The dataset
    stores many more rows; the generator does not need them, which keeps generation cheap.)"""
    sql_idx = [t["turn_index"] for t in turns if t.get("output") is not None]
    recent = set(sql_idx[-full_results:]) | set(keep_full)
    out = []
    for t in turns:
        thread = f" | thread {t['thread']}" if t.get("thread") is not None else ""
        out.append(f"[{t['turn_index']}] {t['turn_type']}{thread} | USER: {t['user_query']}")
        if t.get("sql_query"):
            out.append(f"    SQL: {t['sql_query']}")
        if t.get("output") is not None:
            text = t["output"].render(preview_rows)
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
def setting(sk: Skeleton) -> str:
    """Business context from the database catalog (empty when the catalog has no descriptions)."""
    tables = sorted({t for th in sk.threads for t in th.tables})
    ctx = context_block(sk.db_id, tables)
    return f"# Setting\n{ctx}\nWrite the analyst's lines in this voice and setting.\n\n" if ctx else ""


def chunk_prompt(*, sk: Skeleton, schema_text: str, filters_text: str, history: list[dict], chunk: list[TurnSpec],
                 conditioned_text: str, full_results: int = 12, preview_rows: int = 5) -> str:
    keep = {s.ref.origin_turn for s in chunk if s.ref is not None} | \
           {s.return_to_turn for s in chunk if s.return_to_turn is not None}
    return template("chunk").substitute(
        guide=_static("guide"), example=_static("example"), setting=setting(sk), db_id=sk.db_id, schema=schema_text,
        filters=filters_text, threads=format_threads(sk),
        history=format_history(history, full_results, keep, preview_rows), conditioned=conditioned_text or "  (no thread has a query yet)",
        n=len(chunk), plan="\n".join(describe_spec(s, sk) for s in chunk),
        indices=[s.index for s in chunk], fields=_fields(TurnDraft),
    )


def repair_prompt(*, sk: Skeleton, schema_text: str, history: list[dict], spec: TurnSpec, turn: dict, code: str,
                  problem: str, observed: str, conditioned_text: str, full_results: int = 12,
                  preview_rows: int = 5) -> str:
    keep = {x for x in (spec.ref.origin_turn if spec.ref else None, spec.return_to_turn) if x is not None}
    style = ("elliptical (relying on the conversation, not restating inherited values)" if spec.elliptical
             else "explicit")
    return template("repair").substitute(
        guide=_static("guide"), setting=setting(sk), db_id=sk.db_id, schema=schema_text,
        history=format_history(history, full_results, keep, preview_rows), plan=describe_spec(spec, sk),
        user_query=turn["user_query"], sql_query=turn["sql_query"], observed=observed, code=code, problem=problem,
        conditioned=conditioned_text or "  (none)", style=style, fields=_fields(TurnFix),
    )


__all__ = ["system", "chunk_prompt", "repair_prompt", "describe_spec", "format_history", "ChunkDraft", "TurnFix"]
