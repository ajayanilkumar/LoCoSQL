"""LoCoSQL conversation generator: plan -> ground -> write -> verify -> repair -> annotate.

For one conversation:
  1. **Plan** (:mod:`.skeleton`): the turn-by-turn discourse structure is fixed in code (threads, returns,
     chitchat, overrides, drops, elliptical turns, list turns, tool-output references).
  2. **Ground** (:mod:`.grounding`): profile the session's columns and execute candidate WHERE clauses.
  3. **Write**: the LLM realizes the plan chunk by chunk (:mod:`.prompts`, reply validated against
     :class:`.schemas.ChunkDraft`), seeing the conversation so far with each query's result. A chunk ends
     right before every tool-output reference, so the reference target is chosen (:mod:`.references`)
     from results that actually exist, and injected into the plan line.
  4. **Verify** (:mod:`.verifier`): every gold query is executed; failures go back for repair
     (:class:`.schemas.TurnFix`) with the verifier's reason and the filters that still return rows.
  5. **Annotate**: state atoms and context dependencies (:mod:`locosql.state`), tool-output references,
     per-turn context length in tokens with tool outputs (:mod:`locosql.render`); the record is built as
     :class:`.schemas.Conversation`.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..atoms import kind
from ..catalog import entry as catalog_entry
from ..db import Database
from ..llm import LLM
from ..render import count_tokens, render_turn
from ..state import analyze
from . import prompts
from .budget import Budget
from .grounding import FilterCandidate, candidate_filters, conditioned_filters, format_filters, grounded_schema
from .references import pick_target
from .schemas import (ChunkDraft, ContextDependency, Conversation, ConversationStats, GeneratorInfo,
                      GroundTruthAtoms, PlanInfo, ResultInfo, ThreadInfo, ToolOutputReference, Turn, TurnFix, Usage)
from .skeleton import Dials, Skeleton, TurnSpec, plan_session
from .verifier import Verifier, sql_literals

VERSION = "1.1"


class GenerationFailed(RuntimeError):
    pass


@dataclass
class GenConfig:
    chunk_size: int = 10              # planned turns per LLM call (a chunk also ends before each tool ref)
    max_repairs: int = 2              # repair rounds per failing turn
    max_chunk_retries: int = 2        # fresh attempts per chunk when a turn cannot be repaired
    values_per_column: int = 6        # example values per column in the schema profile
    filters_per_table: int = 14       # verified WHERE clauses injected per table
    conditioned_filters: int = 8      # filters re-verified on top of each thread's current query
    preview_rows: int = 5             # result rows the GENERATOR sees per recent turn (keeps generation cheap)
    full_results: int = 12            # recent SQL turns whose rows the generator sees (older: header only)
    dataset_rows: int = 50            # result rows STORED per turn (what evaluated models see; long contexts)
    ref_distance_weights: dict[str, float] = field(default_factory=lambda: {"near": 0.25, "mid": 0.35, "far": 0.4})
    ref_named_rate: float = 0.35      # share of tool-output references that name the item (vs. describe it)
    ref_cross_thread: bool = True     # allow referencing outputs of other topic threads
    temperature: float | None = 0.8
    max_tokens: int | None = None
    llm_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Tally:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost: float = 0.0


def _norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


def make_chunks(turns: list[TurnSpec], size: int) -> list[list[TurnSpec]]:
    """Consecutive chunks of at most ``size`` turns; a new chunk starts at every tool-output reference so its
    target can be chosen from results that already exist."""
    chunks: list[list[TurnSpec]] = []
    for s in turns:
        if not chunks or len(chunks[-1]) >= size or (s.op == "tool_output_ref" and chunks[-1]):
            chunks.append([])
        chunks[-1].append(s)
    return chunks


class Generator:
    def __init__(self, llm: LLM, cfg: GenConfig | None = None, db_root: str | None = None,
                 budget: Budget | None = None):
        self.llm = llm
        self.cfg = cfg or GenConfig()
        self.db_root = db_root
        self.budget = budget or Budget(None, None)

    # ---- helpers -----------------------------------------------------------------
    def _db(self, db_id: str) -> Database:
        return Database(db_id, self.db_root) if self.db_root else Database(db_id)

    def _call(self, prompt: str, schema: type[BaseModel], tag: str, tally: _Tally) -> Any:
        self.budget.check()
        r = self.llm.generate(prompt, system=prompts.system(), schema=schema, temperature=self.cfg.temperature,
                              max_tokens=self.cfg.max_tokens, cache_tag=tag, **self.cfg.llm_kwargs)
        if not r.cached:
            tally.calls += 1
            tally.input_tokens += r.input_tokens
            tally.output_tokens += r.output_tokens
            tally.cached_input_tokens += r.cached_input_tokens
            tally.cost += self.budget.charge(r.input_tokens, r.output_tokens, r.cached_input_tokens)
        return r.parsed

    @staticmethod
    def _state_sql(spec: TurnSpec, history: list[dict]) -> str | None:
        """The query this turn builds on: the return target for returns, else the thread's latest query."""
        if spec.type == "return" and spec.return_to_turn is not None:
            t = next((h for h in history if h["turn_index"] == spec.return_to_turn), None)
            return t["sql_query"] if t else None
        last = next((h for h in reversed(history) if h.get("thread") == spec.thread and h.get("output")), None)
        return last["sql_query"] if last else None

    def _conditioned(self, db: Database, sk: Skeleton, cands: dict[str, list[FilterCandidate]],
                     history: list[dict], threads: list[int]) -> str:
        """Verified filters that keep each thread's CURRENT query non-empty."""
        blocks = []
        for th in dict.fromkeys(threads):
            last = next((h for h in reversed(history) if h.get("thread") == th and h.get("output")), None)
            if last is None:
                continue
            pool = [c for t in sk.threads[th].tables for c in cands[t]]
            got = conditioned_filters(db, last["sql_query"], pool, self.cfg.conditioned_filters)
            blocks.append(f"thread {th} (current query: {last['sql_query']})\n{format_filters(got)}")
        return "\n".join(blocks)

    def _assign_ref(self, db: Database, sk: Skeleton, spec: TurnSpec, history: list[dict], rng: random.Random):
        spec.ref = pick_target(db, turn_index=spec.index, thread=spec.thread,
                               thread_tables=sk.threads[spec.thread].tables, base_sql=self._state_sql(spec, history),
                               history=history, rng=rng, distance_weights=self.cfg.ref_distance_weights,
                               named_rate=self.cfg.ref_named_rate, cross_thread=self.cfg.ref_cross_thread)
        if spec.ref is None:  # nothing referable yet: fall back to an ordinary edit
            spec.op = None if spec.type == "return" else "filter"

    # ---- main --------------------------------------------------------------------
    def generate(self, conversation_id: str, db_id: str, dials: Dials, seed: int) -> dict:
        db = self._db(db_id)
        rng = random.Random(seed)
        sk = plan_session(db, rng, dials)
        tables = sorted({t for th in sk.threads for t in th.tables})
        schema_text = grounded_schema(db, tables, self.cfg.values_per_column)
        cands = {t: candidate_filters(db, t, limit=self.cfg.filters_per_table) for t in tables}
        filters_text = "\n".join(f"{t}:\n{format_filters(cands[t])}" for t in tables)
        verifier = Verifier(db, keep_rows=self.cfg.dataset_rows)
        schema = db.column_map()
        tally = _Tally()
        history: list[dict] = []
        n_repairs = n_chunk_retries = 0

        for chunk in make_chunks(sk.turns, self.cfg.chunk_size):
            start = chunk[0].index
            for s in chunk:
                if s.op == "tool_output_ref" and s.ref is None:
                    self._assign_ref(db, sk, s, history, rng)
            for attempt in range(self.cfg.max_chunk_retries + 1):
                tag = f"{conversation_id}|{seed}|{start}|{attempt}"
                threads = [s.thread for s in chunk if s.thread is not None]
                prompt = prompts.chunk_prompt(sk=sk, schema_text=schema_text, filters_text=filters_text,
                                              history=history, chunk=chunk, full_results=self.cfg.full_results,
                                              preview_rows=self.cfg.preview_rows,
                                              conditioned_text=self._conditioned(db, sk, cands, history, threads))
                out: ChunkDraft = self._call(prompt, ChunkDraft, tag, tally)
                by_idx = {t.turn_index: t for t in out.turns}
                if any(s.index not in by_idx for s in chunk):
                    n_chunk_retries += 1
                    continue
                new: list[dict] = []
                failed = False
                for spec in chunk:
                    g = by_idx[spec.index]
                    chit = spec.type == "chitchat"
                    turn = {"turn_index": spec.index, "turn_type": spec.type, "thread": spec.thread,
                            "user_query": g.user_query.strip(),
                            "sql_query": "" if chit else g.sql_query.strip().rstrip(";"),
                            "has_elliptical_ref": False if chit else bool(g.has_elliptical_ref),
                            "required_context": [] if chit else list(g.required_context),
                            "output": None, "repair_log": [], "literals": set()}
                    if not chit:
                        ok, r = self._verify_and_repair(db, sk, spec, turn, history + new, verifier, schema_text,
                                                        cands, tag, tally)
                        n_repairs += r
                        if not ok:
                            failed = True
                            break
                        turn["literals"] = sql_literals(turn["sql_query"], schema)
                    new.append(turn)
                if not failed:
                    history.extend(new)
                    break
                n_chunk_retries += 1
            else:
                raise GenerationFailed(f"{conversation_id}: chunk starting at turn {start} failed verification")

        usage = Usage(calls=tally.calls, input_tokens=tally.input_tokens, output_tokens=tally.output_tokens,
                      cached_input_tokens=tally.cached_input_tokens, cost_usd=round(tally.cost, 4) if self.budget.price else None)
        return self.finalize(conversation_id, db, sk, history, seed, n_repairs, n_chunk_retries, usage)

    def _verify_and_repair(self, db, sk, spec, turn, history, verifier, schema_text, cands, tag, tally):
        def verify():
            return verifier.verify(turn_type=spec.type, thread=spec.thread, thread_tables=sk.threads[spec.thread].tables,
                                   user_query=turn["user_query"], sql=turn["sql_query"], history=history,
                                   return_to_turn=spec.return_to_turn, ref=spec.ref)

        v = verify()
        r = 0
        while not v.ok and r < self.cfg.max_repairs:
            r += 1
            turn["repair_log"].append(v.code)
            observed = "" if v.output is None else \
                "It ran and returned:\n    " + v.output.render(self.cfg.preview_rows)
            fix: TurnFix = self._call(
                prompts.repair_prompt(sk=sk, schema_text=schema_text, history=history, spec=spec, turn=turn,
                                      code=v.code, problem=v.message, observed=observed,
                                      conditioned_text=self._conditioned(db, sk, cands, history, [spec.thread]),
                                      full_results=self.cfg.full_results, preview_rows=self.cfg.preview_rows),
                TurnFix, f"{tag}|repair{spec.index}|{r}", tally)
            turn.update(user_query=fix.user_query.strip(), sql_query=fix.sql_query.strip().rstrip(";"),
                        has_elliptical_ref=bool(fix.has_elliptical_ref), required_context=list(fix.required_context))
            v = verify()
        if v.ok:
            turn["output"] = v.output
        return v.ok, r

    # ---- annotation --------------------------------------------------------------
    def finalize(self, conversation_id: str, db: Database, sk: Skeleton, turns: list[dict], seed: int,
                 n_repairs: int, n_chunk_retries: int, usage: Usage | None = None) -> dict:
        states = analyze([t["user_query"] for t in turns],
                         [None if t["turn_type"] == "chitchat" else t["sql_query"] for t in turns], db.column_map())
        out_turns: list[Turn] = []
        context = 0
        result_tokens = 0
        for spec, t, st in zip(sk.turns, turns, states):
            prior_sql = " ".join(_norm_sql(x["sql_query"]) for x in turns[:t["turn_index"]] if x["sql_query"])
            linted = [c for c in t["required_context"] if _norm_sql(c) and _norm_sql(c) in prior_sql]
            new_atoms = sorted(a for a in st.atoms if a not in st.inherited)
            o = t["output"]
            refs = [ToolOutputReference(**spec.ref.record())] if spec.ref is not None and o is not None else []
            flags = []
            if t["turn_type"] in ("refine", "override", "drop") and not st.inherited:
                flags.append("no_inherited_state")
            if spec.elliptical and not st.required and not refs:
                flags.append("planned_elliptical_without_required_context")
            result = ResultInfo(num_rows=o.num_rows, columns=o.columns, rows=o.rows, hash=o.hash) if o else None
            out_turns.append(Turn(
                turn_index=t["turn_index"], turn_type=t["turn_type"], thread_id=spec.thread,
                return_to_turn=spec.return_to_turn, user_query=t["user_query"], sql_query=t["sql_query"],
                is_chitchat=t["turn_type"] == "chitchat", has_elliptical_ref=t["has_elliptical_ref"],
                planned_elliptical=spec.elliptical, planned_op=spec.op,
                ground_truth_atoms=GroundTruthAtoms(
                    entities=[a for a in new_atoms if kind(a) in ("table", "select", "group", "order")],
                    logic=[a for a in new_atoms if kind(a) not in ("table", "select", "group", "order")]),
                required_context=linted, state_atoms=sorted(st.atoms),
                context_dependencies=[ContextDependency(atom=a, origin_turn=org, distance=t["turn_index"] - org)
                                      for a, org in sorted(st.required.items())],
                is_topic_switch=st.switch, is_return=st.is_return,
                references_tool_output=bool(refs), tool_output_references=refs, context_tokens=context,
                result=result, repairs=len(t["repair_log"]), repair_log=t["repair_log"], flags=flags,
            ))
            rendered = render_turn(t["turn_index"], t["user_query"], t["sql_query"],
                                   result.model_dump() if result else None)
            n = count_tokens(rendered) + 1
            context += n
            if result:
                result_tokens += n - count_tokens(render_turn(t["turn_index"], t["user_query"], t["sql_query"])) - 1
        all_refs = [r for t in out_turns for r in t.tool_output_references]
        stats = ConversationStats(
            total_tokens=context, tool_output_tokens=max(0, result_tokens),
            num_tool_output_references=len(all_refs),
            max_reference_distance=max((r.distance for r in all_refs), default=0),
            max_dependency_distance=max((d.distance for t in out_turns for d in t.context_dependencies), default=0))
        conv = Conversation(
            conversation_id=conversation_id, version=VERSION, db_id=db.db_id, db_source=db.source,
            db_domain=catalog_entry(db.db_id).get("domain", ""), db_cluster=catalog_entry(db.db_id).get("cluster"),
            generator=GeneratorInfo(model=self.llm.spec, seed=seed, repairs=n_repairs, chunk_retries=n_chunk_retries,
                                    usage=usage or Usage()),
            plan=PlanInfo(dials=sk.to_dict()["dials"], threads=[ThreadInfo(**th) for th in sk.to_dict()["threads"]]),
            stats=stats, turns=out_turns,
        )
        return conv.model_dump()


def dumps(conv: dict) -> str:
    return json.dumps(conv, ensure_ascii=False, default=str)
