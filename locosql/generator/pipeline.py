"""LoCoSQL conversation generator: plan -> write -> verify -> repair -> annotate.

For one conversation:
  1. **Plan** (:mod:`.skeleton`): the turn-by-turn discourse structure is fixed in code (threads, returns,
     chitchat, overrides, drops, elliptical turns, result references).
  2. **Ground** (:mod:`.grounding`): profile the session's columns and execute candidate WHERE clauses.
  3. **Write**: the LLM realizes the plan chunk by chunk (:mod:`.prompts`, reply validated against
     :class:`.schemas.ChunkDraft`), seeing the conversation so far *with each query's result*.
  4. **Verify** (:mod:`.verifier`): every gold query is executed; empty results, wrong tables, unrestored
     returns, no-op edits and broken result references are sent back for repair (:class:`.schemas.TurnFix`).
  5. **Annotate** (:mod:`locosql.state`): state atoms, context dependencies with distances, threads,
     returns; result dependencies from the verifier. The record is built as :class:`.schemas.Conversation`.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..atoms import kind
from ..db import Database
from ..llm import LLM
from ..state import analyze
from . import prompts
from .budget import Budget
from .grounding import FilterCandidate, candidate_filters, conditioned_filters, format_filters, grounded_schema
from .schemas import (ChunkDraft, ContextDependency, Conversation, GeneratorInfo, GroundTruthAtoms, PlanInfo,
                      ResultDependency, ResultInfo, ThreadInfo, Turn, TurnFix, Usage)
from .skeleton import Dials, Skeleton, TurnSpec, plan_session
from .verifier import Verifier

VERSION = "1.1"


class GenerationFailed(RuntimeError):
    pass


@dataclass
class GenConfig:
    chunk_size: int = 10              # planned turns per LLM call
    max_repairs: int = 2              # repair rounds per failing turn
    max_chunk_retries: int = 2        # fresh attempts per chunk when a turn cannot be repaired
    values_per_column: int = 6        # example values per column in the schema profile
    filters_per_table: int = 14       # verified WHERE clauses injected per table
    conditioned_filters: int = 8      # filters re-verified on top of each thread's current query
    preview_rows: int = 5             # rows of each tool output kept (prompt + dataset)
    full_results: int = 12            # recent SQL turns whose result rows stay in the prompt
    temperature: float | None = 0.8
    max_tokens: int | None = None
    llm_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Tally:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


def _norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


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
            tally.cost += self.budget.charge(r.input_tokens, r.output_tokens)
        return r.parsed

    def _thread_filters(self, sk: Skeleton, cands: dict[str, list[FilterCandidate]], thread: int) -> list:
        return [c for t in sk.threads[thread].tables for c in cands[t]]

    def _conditioned(self, db: Database, sk: Skeleton, cands: dict, history: list[dict], threads: list[int]) -> str:
        """Verified filters that keep each thread's CURRENT query non-empty."""
        blocks = []
        for th in dict.fromkeys(threads):
            last = next((h for h in reversed(history) if h.get("thread") == th and h.get("output")), None)
            if last is None:
                continue
            got = conditioned_filters(db, last["sql_query"], self._thread_filters(sk, cands, th),
                                      self.cfg.conditioned_filters)
            blocks.append(f"thread {th} (current query: {last['sql_query']})\n{format_filters(got)}")
        return "\n".join(blocks)

    @staticmethod
    def _pick_ref(spec: TurnSpec, history: list[dict], rng: random.Random) -> None:
        """Choose which earlier result a result_ref turn points at (only results already shown)."""
        options = [h for h in history if h.get("thread") == spec.thread and h.get("output")
                   and h["output"].num_rows >= 2]
        if not options:
            spec.op, spec.ref_turn = "filter", None
            return
        spec.ref_turn = (options[-1] if rng.random() < 0.6 else rng.choice(options))["turn_index"]

    # ---- main --------------------------------------------------------------------
    def generate(self, conversation_id: str, db_id: str, dials: Dials, seed: int) -> dict:
        db = self._db(db_id)
        rng = random.Random(seed)
        sk = plan_session(db, rng, dials)
        tables = sorted({t for th in sk.threads for t in th.tables})
        schema_text = grounded_schema(db, tables, self.cfg.values_per_column)
        cands = {t: candidate_filters(db, t, limit=self.cfg.filters_per_table) for t in tables}
        filters_text = "\n".join(f"{t}:\n{format_filters(cands[t])}" for t in tables)
        verifier = Verifier(db, preview_rows=self.cfg.preview_rows)
        tally = _Tally()
        history: list[dict] = []
        n_repairs = n_chunk_retries = 0

        for start in range(0, len(sk.turns), self.cfg.chunk_size):
            chunk = sk.turns[start:start + self.cfg.chunk_size]
            for s in chunk:
                if s.op == "result_ref" and s.ref_turn is None:
                    self._pick_ref(s, history, rng)
            for attempt in range(self.cfg.max_chunk_retries + 1):
                tag = f"{conversation_id}|{seed}|{start}|{attempt}"
                threads = [s.thread for s in chunk if s.thread is not None]
                prompt = prompts.chunk_prompt(sk=sk, schema_text=schema_text, filters_text=filters_text,
                                              history=history, chunk=chunk, full_results=self.cfg.full_results,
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
                            "output": None, "result_ref": None, "repair_log": []}
                    if not chit:
                        ok, r = self._verify_and_repair(db, sk, spec, turn, history + new, verifier, schema_text,
                                                        cands, tag, tally)
                        n_repairs += r
                        if not ok:
                            failed = True
                            break
                    new.append(turn)
                if not failed:
                    history.extend(new)
                    break
                n_chunk_retries += 1
            else:
                raise GenerationFailed(f"{conversation_id}: chunk starting at turn {start} failed verification")

        usage = Usage(calls=tally.calls, input_tokens=tally.input_tokens, output_tokens=tally.output_tokens,
                      cost_usd=round(tally.cost, 4) if self.budget.price else None)
        return self.finalize(conversation_id, db, sk, history, seed, n_repairs, n_chunk_retries, usage)

    def _verify_and_repair(self, db, sk, spec, turn, history, verifier, schema_text, cands, tag, tally):
        def verify():
            return verifier.verify(turn_type=spec.type, thread=spec.thread, thread_tables=sk.threads[spec.thread].tables,
                                   user_query=turn["user_query"], sql=turn["sql_query"], history=history,
                                   return_to_turn=spec.return_to_turn, ref_turn=spec.ref_turn)

        v = verify()
        r = 0
        while not v.ok and r < self.cfg.max_repairs:
            r += 1
            turn["repair_log"].append(v.code)
            observed = ""
            if v.output is not None:
                observed = "It ran and returned:\n    " + v.output.render()
            fix: TurnFix = self._call(
                prompts.repair_prompt(sk=sk, schema_text=schema_text, history=history, spec=spec, turn=turn,
                                      code=v.code, problem=v.message, observed=observed,
                                      conditioned_text=self._conditioned(db, sk, cands, history, [spec.thread]),
                                      full_results=self.cfg.full_results),
                TurnFix, f"{tag}|repair{spec.index}|{r}", tally)
            turn.update(user_query=fix.user_query.strip(), sql_query=fix.sql_query.strip().rstrip(";"),
                        has_elliptical_ref=bool(fix.has_elliptical_ref), required_context=list(fix.required_context))
            v = verify()
        if v.ok:
            turn["output"], turn["result_ref"] = v.output, v.result_ref
        return v.ok, r

    # ---- annotation --------------------------------------------------------------
    def finalize(self, conversation_id: str, db: Database, sk: Skeleton, turns: list[dict], seed: int,
                 n_repairs: int, n_chunk_retries: int, usage: Usage | None = None) -> dict:
        states = analyze([t["user_query"] for t in turns],
                         [None if t["turn_type"] == "chitchat" else t["sql_query"] for t in turns], db.column_map())
        out_turns = []
        for spec, t, st in zip(sk.turns, turns, states):
            prior_sql = " ".join(_norm_sql(x["sql_query"]) for x in turns[:t["turn_index"]] if x["sql_query"])
            linted = [c for c in t["required_context"] if _norm_sql(c) and _norm_sql(c) in prior_sql]
            new_atoms = sorted(a for a in st.atoms if a not in st.inherited)
            flags = []
            if t["turn_type"] in ("refine", "override", "drop") and not st.inherited:
                flags.append("no_inherited_state")
            if spec.elliptical and not st.required and not t["result_ref"]:
                flags.append("planned_elliptical_without_required_context")
            o, ref = t["output"], t["result_ref"]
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
                is_topic_switch=st.switch, is_return=st.is_return, result_ref_turn=spec.ref_turn,
                result_dependencies=[ResultDependency(**ref, distance=t["turn_index"] - ref["origin_turn"])] if ref else [],
                result=ResultInfo(num_rows=o.num_rows, columns=o.columns, rows=o.rows, hash=o.hash) if o else None,
                repairs=len(t["repair_log"]), repair_log=t["repair_log"], flags=flags,
            ))
        conv = Conversation(
            conversation_id=conversation_id, version=VERSION, db_id=db.db_id,
            generator=GeneratorInfo(model=self.llm.spec, seed=seed, repairs=n_repairs, chunk_retries=n_chunk_retries,
                                    usage=usage or Usage()),
            plan=PlanInfo(dials=sk.to_dict()["dials"], threads=[ThreadInfo(**th) for th in sk.to_dict()["threads"]]),
            turns=out_turns,
        )
        return conv.model_dump()


def dumps(conv: dict) -> str:
    return json.dumps(conv, ensure_ascii=False, default=str)
