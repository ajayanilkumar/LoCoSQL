"""Offline cost estimate for evaluation runs: renders every prompt the runner would send (with gold
history) and counts tokens. No API calls.

Prompt caching: providers bill a repeated prompt prefix at a discount (OpenAI: automatic, ~10% of the input
price). Calls for the same dialogue share the system + schema prefix, and with ``full`` history each prompt
extends the previous one, so most of its input is cached. Both the cached and uncached costs are shown.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..datasets import Dialogue
from ..db import Database
from ..generator.budget import Price
from ..render import count_tokens, render_result
from .runner import SYSTEM
from .strategies import SUMMARY_PROMPT, Strategy, Turn

OUT_PER_CALL = 250        # parser reply (+ light reasoning); summary calls produce ~MEMORY tokens
MEMORY_TOKENS = 350       # rsum memory size (<= 250 words)


@dataclass
class Estimate:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    max_prompt: int = 0

    def cost(self, price: Price, with_cache: bool = True) -> float:
        return price.cost(self.input_tokens, self.output_tokens, self.cached_input_tokens if with_cache else 0)


def estimate_dialogue(d: Dialogue, strategy: str, results: bool, result_rows: int, values_per_column: int = 3,
                      max_turns: int | None = None) -> Estimate:
    db = Database(d.db_id)
    prefix = count_tokens(SYSTEM) + count_tokens(db.schema_prompt(values_per_column=values_per_column))
    strat = Strategy.make(strategy, llm=object() if strategy.split("-")[0] in ("rsum", "rewrite") else None)
    strat.llm = None  # never called: memory updates are simulated below
    e = Estimate()
    prev_prompt = 0
    n = len(d) if max_turns is None else min(len(d), max_turns)
    for t in range(n):
        utt, sql = d.utterances[t], d.sqls[t] or ""
        base = strat.base
        if base == "rsum":
            ctx_tokens = MEMORY_TOKENS + count_tokens(strat.history[-1].utterance + strat.history[-1].sql +
                                                      strat.history[-1].result) if strat.history else 0
        elif base == "rewrite":
            ctx_tokens = 0
        else:
            ctx, _ = strat.context(utt, [])
            ctx_tokens = count_tokens(ctx)
        prompt = prefix + ctx_tokens + count_tokens(utt) + 30
        e.calls += 1
        e.input_tokens += prompt
        # cached prefix: system+schema always; with full history the whole previous prompt (append-only)
        e.cached_input_tokens += min(prev_prompt, prompt) if base == "full" else (prefix if t else 0)
        e.output_tokens += OUT_PER_CALL
        e.max_prompt = max(e.max_prompt, prompt)
        prev_prompt = prompt
        shown = ""
        meta = d.turn_meta[t] if d.turn_meta and t < len(d.turn_meta) else {}
        if results and sql:
            r = meta.get("result")
            if r:
                shown = render_result(r["columns"], r["rows"], r["num_rows"], result_rows)
            else:
                ex = db.execute(sql)
                shown = render_result(ex.columns, [list(x) for x in ex.rows[:result_rows]], len(ex.rows),
                                      result_rows) if ex.ok else ""
        if base in ("rsum", "rewrite"):  # one extra call per turn: memory update / rewrite
            extra_in = count_tokens(SUMMARY_PROMPT) + MEMORY_TOKENS + count_tokens(utt + sql + shown)
            if base == "rewrite":
                extra_in = count_tokens(SUMMARY_PROMPT) + sum(count_tokens(x.utterance + x.sql + x.result)
                                                              for x in strat.history)
            e.calls += 1
            e.input_tokens += extra_in
            e.output_tokens += MEMORY_TOKENS if base == "rsum" else 60
        strat.history.append(Turn(utt, sql, shown))
    return e
