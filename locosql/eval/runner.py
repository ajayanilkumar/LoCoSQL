"""Run a Text-to-SQL model with a context strategy over a dataset and score every turn."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from tqdm import tqdm

from ..atoms import atomize
from ..datasets import Dialogue
from ..db import Database, ExecResult, results_match
from ..llm import LLM
from ..render import count_tokens, render_result
from ..state import analyze
from .judge import judge_summary
from .metrics import scr, stale_filters, state_pr
from .strategies import Strategy

SYSTEM = """You are an expert SQL assistant helping an analyst explore a SQLite database over a long \
conversation. For the analyst's latest message, write ONE SQLite query that answers it, taking into account \
everything from the conversation that still applies. If the latest message does not ask for data (small \
talk, thanks, comments), return an empty string as the SQL."""

n_tokens = count_tokens


class SQLOut(BaseModel):
    sql: str


@dataclass
class RunConfig:
    strategy: str
    history: str = "pred"          # "pred": the system's own earlier SQL; "gold": teacher-forced
    values_per_column: int = 3
    judge_rate: float = 0.0        # fraction of rsum turns also scored by the LLM judge
    max_turns: int | None = None
    results: bool = False          # history includes each query's tool output (result-bearing histories)
    result_rows: int = 50          # rows of each tool output shown


def _sample(key: str, rate: float) -> bool:
    return rate > 0 and int(hashlib.md5(key.encode()).hexdigest(), 16) % 10_000 < rate * 10_000


def _labels(d: Dialogue, t: int) -> dict:
    if not d.turn_meta:
        return {"elliptical": None, "turn_type": None, "tool_ref": None, "tool_ref_distance": None}
    m = d.turn_meta[t]
    refs = m.get("tool_output_references") or []
    return {"elliptical": m.get("has_elliptical_ref"), "turn_type": m.get("turn_type") or m.get("type"),
            "tool_ref": bool(m.get("references_tool_output")) if "references_tool_output" in m else None,
            "tool_ref_distance": max((r["distance"] for r in refs), default=None),
            "tool_ref_style": refs[0]["style"] if refs else None}


def _shown(r: ExecResult, rows: int) -> str:
    """What the analyst sees after the system runs its query."""
    if not r.ok:
        return f"ERROR: {r.error}"
    return render_result(r.columns, [list(x) for x in r.rows[:rows]], len(r.rows), rows)


def run_dialogue(d: Dialogue, parser: LLM, cfg: RunConfig, aux: LLM | None = None,
                 judge: LLM | None = None) -> list[dict]:
    db = Database(d.db_id)
    schema = db.column_map()
    schema_text = db.schema_prompt(values_per_column=cfg.values_per_column)
    gold_states = analyze(d.utterances, d.sqls, schema)
    strat = Strategy.make(cfg.strategy, aux)
    earlier_gold: set[str] = set()
    records = []
    n = len(d) if cfg.max_turns is None else min(len(d), cfg.max_turns)
    for t in range(n):
        utt, gold_sql, st = d.utterances[t], d.sqls[t], gold_states[t]
        memory_before = strat.memory
        ctx, q = strat.context(utt, sorted(st.required) if st.is_sql else [])
        prompt = (f"Database schema (with example values):\n{schema_text}\n\n"
                  + (f"Conversation context:\n{ctx}\n\n" if ctx else "")
                  + f"Latest message from the analyst: {q}\n\nReturn JSON {{\"sql\": \"...\"}}.")
        pred = (parser.generate(prompt, system=SYSTEM, schema=SQLOut, temperature=0).parsed.sql or "").strip()
        pred = pred.strip("`").removeprefix("sql").strip().rstrip(";")
        rec = {"dialogue_id": d.id, "source": d.source, "db_id": d.db_id, "turn": t, "utterance": utt,
               "gold_sql": gold_sql, "pred_sql": pred, "is_sql_turn": st.is_sql,
               "context_tokens": n_tokens(ctx), "rewritten": q if q != utt else None, **_labels(d, t)}
        if st.is_sql:
            g = db.execute(gold_sql)
            p = db.execute(pred) if pred else ExecResult(False, error="no sql")
            valid_gold = g.ok and not g.empty
            ex = (p.ok and results_match(g.rows, p.rows, order_matters="order by" in gold_sql.lower())) \
                if valid_gold else None
            pred_atoms = atomize(pred, schema) if pred else set()
            sp, sr = state_pr(pred_atoms, st.atoms)
            stale = stale_filters(pred_atoms, st.atoms, earlier_gold)
            rec.update(ex=ex, gold_valid=valid_gold, pred_exec_ok=p.ok, state_p=sp, state_r=sr,
                       stale=stale, n_stale=len(stale), context_dependent=st.context_dependent,
                       required=sorted(st.required), max_distance=st.max_distance, is_switch=st.switch,
                       is_return=st.is_return)
            if strat.base == "rsum":
                rec["memory"] = memory_before
                rec["scr"] = scr(sorted(st.required), memory_before)
                if judge is not None and rec["scr"] is not None and _sample(f"{d.id}|{t}", cfg.judge_rate):
                    rec["judge"] = judge_summary(judge, strat.history, memory_before)
            earlier_gold |= st.atoms
        else:
            rec.update(abstained=not pred, max_distance=0, context_dependent=False, is_switch=False,
                       is_return=False, n_stale=0)
        records.append(rec)
        shown = ""
        if cfg.results and st.is_sql:
            shown = _shown(p if cfg.history == "pred" else g, cfg.result_rows) if (pred or cfg.history == "gold") \
                else ""
        strat.update(utt, pred if cfg.history == "pred" else (gold_sql or ""), shown)
    return records


def run(dialogues: list[Dialogue], parser: LLM, cfg: RunConfig, out: Path, aux: LLM | None = None,
        judge: LLM | None = None, workers: int = 4) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["dialogue_id"] for l in out.open() if l.strip()}
    todo = [d for d in dialogues if d.id not in done]
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_dialogue, d, parser, cfg, aux, judge): d for d in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{parser.spec} {cfg.strategy}"):
            try:
                recs = fut.result()
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                print(f"[error] {futs[fut].id}: {type(e).__name__}: {e}")
                continue
            with lock, out.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r, default=str) + "\n")
    return out
