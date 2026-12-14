"""LoCoSQL v1 conversation generator.

Pipeline for one conversation:
  1. ``plan_session``: build the turn-by-turn skeleton in code (threads, returns, chitchat, overrides...).
  2. Ask the LLM to realize the skeleton chunk by chunk (utterance + gold SQL per turn), with the schema
     *and sampled column values* in the prompt.
  3. Validate every SQL turn: parses, executes, NON-EMPTY result, only the thread's tables, and return turns
     actually restore the target state. Failing turns are sent back for repair (bounded); a chunk that
     cannot be repaired is regenerated.
  4. Derive deterministic annotations with :mod:`locosql.state` (state atoms, context dependencies with
     origin turn and distance, threads) and lint the LLM's ``required_context``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ..atoms import atomize, kind
from ..db import Database, _norm_val
from ..llm import LLM
from ..state import analyze
from . import prompts
from .skeleton import Dials, Skeleton, TurnSpec, plan_session

VERSION = "1.0"


class GenTurn(BaseModel):
    turn_index: int
    user_query: str
    sql_query: str
    has_elliptical_ref: bool
    required_context: list[str]


class GenChunk(BaseModel):
    turns: list[GenTurn]


class RepairOut(BaseModel):
    user_query: str
    sql_query: str
    has_elliptical_ref: bool
    required_context: list[str]


class GenerationFailed(RuntimeError):
    pass


@dataclass
class GenConfig:
    chunk_size: int = 10
    max_repairs: int = 2
    max_chunk_retries: int = 2
    values_per_column: int = 6
    temperature: float | None = 0.8
    max_tokens: int | None = None
    llm_kwargs: dict[str, Any] = field(default_factory=dict)


def _norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


def _result_hash(rows: list[tuple]) -> str:
    norm = sorted(repr(tuple(_norm_val(v) for v in r)) for r in rows)
    return hashlib.sha1("\n".join(norm).encode()).hexdigest()[:16]


class Generator:
    def __init__(self, llm: LLM, cfg: GenConfig | None = None, db_root: str | None = None):
        self.llm = llm
        self.cfg = cfg or GenConfig()
        self.db_root = db_root

    # ------------------------------------------------------------------------------
    def _db(self, db_id: str) -> Database:
        return Database(db_id, self.db_root) if self.db_root else Database(db_id)

    def _call(self, prompt: str, schema: type[BaseModel], tag: str) -> Any:
        r = self.llm.generate(prompt, system=prompts.SYSTEM, schema=schema, temperature=self.cfg.temperature,
                              max_tokens=self.cfg.max_tokens, cache_tag=tag, **self.cfg.llm_kwargs)
        return r.parsed

    def check(self, db: Database, sk: Skeleton, spec: TurnSpec, turn: dict, history: list[dict]) -> str | None:
        """Return a description of the problem with this SQL turn, or None if it is valid."""
        sql = turn["sql_query"].strip()
        if not sql:
            return "The SQL query is empty but this is not a chitchat turn."
        atoms = atomize(sql, db.column_map())
        if atoms is None:
            return "The SQL is not a single valid SQLite query (no prose, no code fences)."
        res = db.execute(sql)
        if not res.ok:
            return f"Execution error: {res.error}"
        if res.empty:
            return ("The query returns an empty result (or only NULLs). Use literal values that exist in the "
                    "example values and thresholds inside the observed range.")
        allowed = {t.lower() for t in sk.threads[spec.thread].tables}
        used = {a[6:] for a in atoms if a.startswith("table:")}
        if not used <= allowed:
            return f"Uses tables outside this thread ({sorted(used - allowed)}); only use: {sorted(allowed)}."
        if spec.type == "return" and spec.return_to_turn is not None:
            target = next((t for t in history if t["turn_index"] == spec.return_to_turn), None)
            if target is not None:
                t_atoms = atomize(target["sql_query"], db.column_map()) or set()
                need = {a for a in t_atoms if kind(a) in ("where", "having", "group", "join")}
                missing = need - atoms
                if len(missing) > 1 or (need and missing == need):
                    return (f"A return turn must restore the state of turn {spec.return_to_turn} "
                            f"(SQL: {target['sql_query']}); missing constraints: {sorted(missing)}.")
        sig = hashlib.sha1(repr([tuple(_norm_val(v) for v in r) for r in res.rows]).encode()).hexdigest()
        if spec.type in ("refine", "override", "drop"):
            prev = next((t for t in reversed(history) if t.get("_thread") == spec.thread), None)
            if prev is not None and prev.get("_sig") == sig and _norm_sql(prev["sql_query"]) != _norm_sql(sql):
                return ("This edit does not change the result at all compared with the previous query of this "
                        "thread (a no-op constraint). Make a real change: different rows, columns, grouping or order.")
        turn["_num_rows"] = len(res.rows)
        turn["_hash"] = _result_hash(res.rows)
        turn["_sig"] = sig
        turn["_thread"] = spec.thread
        return None

    # ------------------------------------------------------------------------------
    def generate(self, conversation_id: str, db_id: str, dials: Dials, seed: int) -> dict:
        db = self._db(db_id)
        rng = random.Random(seed)
        sk = plan_session(db, rng, dials)
        tables = sorted({t for th in sk.threads for t in th.tables})
        schema_text = db.schema_prompt(tables=tables, values_per_column=self.cfg.values_per_column)
        history: list[dict] = []
        n_repairs = n_chunk_retries = 0

        specs = sk.turns
        for start in range(0, len(specs), self.cfg.chunk_size):
            chunk = specs[start:start + self.cfg.chunk_size]
            for attempt in range(self.cfg.max_chunk_retries + 1):
                tag = f"{conversation_id}|{seed}|{start}|{attempt}"
                out = self._call(prompts.chunk_prompt(schema_text, sk, history, chunk), GenChunk, tag)
                by_idx = {t.turn_index: t for t in out.turns}
                if any(s.index not in by_idx for s in chunk):
                    n_chunk_retries += 1
                    continue
                new: list[dict] = []
                failed = False
                for spec in chunk:
                    g = by_idx[spec.index]
                    turn = {"turn_index": spec.index, "turn_type": spec.type, "user_query": g.user_query.strip(),
                            "sql_query": "" if spec.type == "chitchat" else g.sql_query.strip().rstrip(";"),
                            "has_elliptical_ref": bool(g.has_elliptical_ref) if spec.type != "chitchat" else False,
                            "required_context": [] if spec.type == "chitchat" else list(g.required_context)}
                    if spec.type != "chitchat":
                        problem = self.check(db, sk, spec, turn, history + new)
                        r = 0
                        while problem and r < self.cfg.max_repairs:
                            r += 1
                            n_repairs += 1
                            fix = self._call(prompts.repair_prompt(schema_text, sk, history + new, spec, turn, problem),
                                             RepairOut, f"{tag}|repair{spec.index}|{r}")
                            turn.update(user_query=fix.user_query.strip(),
                                        sql_query=fix.sql_query.strip().rstrip(";"),
                                        has_elliptical_ref=bool(fix.has_elliptical_ref),
                                        required_context=list(fix.required_context))
                            problem = self.check(db, sk, spec, turn, history + new)
                        if problem:
                            failed = True
                            break
                        turn["_repairs"] = r
                    new.append(turn)
                if not failed:
                    history.extend(new)
                    break
                n_chunk_retries += 1
            else:
                raise GenerationFailed(f"{conversation_id}: chunk starting at turn {start} failed validation")

        return self.finalize(conversation_id, db, sk, history, seed, n_repairs, n_chunk_retries)

    # ------------------------------------------------------------------------------
    def finalize(self, conversation_id: str, db: Database, sk: Skeleton, turns: list[dict], seed: int,
                 n_repairs: int, n_chunk_retries: int) -> dict:
        schema = db.column_map()
        states = analyze([t["user_query"] for t in turns],
                         [None if t["turn_type"] == "chitchat" else t["sql_query"] for t in turns], schema)
        out_turns = []
        for spec, t, st in zip(sk.turns, turns, states):
            prior_sql = " ".join(_norm_sql(x["sql_query"]) for x in turns[:t["turn_index"]] if x["sql_query"])
            linted = [c for c in t["required_context"] if _norm_sql(c) and _norm_sql(c) in prior_sql]
            new_atoms = sorted(a for a in st.atoms if a not in st.inherited)
            flags = []
            if t["turn_type"] in ("refine", "override", "drop") and not st.inherited:
                flags.append("no_inherited_state")
            if spec.elliptical and not st.required:
                flags.append("planned_elliptical_without_required_context")
            out_turns.append({
                "turn_index": t["turn_index"],
                "turn_type": t["turn_type"],
                "thread_id": spec.thread,
                "return_to_turn": spec.return_to_turn,
                "user_query": t["user_query"],
                "sql_query": t["sql_query"],
                "is_chitchat": t["turn_type"] == "chitchat",
                "has_elliptical_ref": t["has_elliptical_ref"],
                "planned_elliptical": spec.elliptical,
                "planned_op": spec.op,
                "ground_truth_atoms": {
                    "entities": [a for a in new_atoms if kind(a) in ("table", "select", "group", "order")],
                    "logic": [a for a in new_atoms if kind(a) not in ("table", "select", "group", "order")],
                },
                "required_context": linted,
                "state_atoms": sorted(st.atoms),
                "context_dependencies": [{"atom": a, "origin_turn": o, "distance": t["turn_index"] - o}
                                         for a, o in sorted(st.required.items())],
                "is_topic_switch": st.switch,
                "is_return": st.is_return,
                "result": {"num_rows": t.get("_num_rows", 0), "hash": t.get("_hash")} if st.is_sql else None,
                "repairs": t.get("_repairs", 0),
                "flags": flags,
            })
        return {
            "conversation_id": conversation_id,
            "version": VERSION,
            "db_id": db.db_id,
            "generator": {"model": self.llm.spec, "seed": seed, "repairs": n_repairs,
                          "chunk_retries": n_chunk_retries},
            "plan": {"dials": sk.to_dict()["dials"], "threads": sk.to_dict()["threads"]},
            "turns": out_turns,
        }


def dumps(conv: dict) -> str:
    return json.dumps(conv, ensure_ascii=False)
