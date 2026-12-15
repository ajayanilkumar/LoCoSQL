"""LoCoSQL evaluation CLI.

Run (one model x one strategy x one dataset; resumable; responses cached):
    python -m locosql.eval.cli run --dataset locosql_v1 --split test --model openai:gpt-5-mini \
        --strategy window-4 --limit 50
    python -m locosql.eval.cli run --dataset cosql_dev --model anthropic:claude-haiku-5-5 --strategy full
    python -m locosql.eval.cli run --dataset locosql_v1 --model openai:gpt-5-mini --strategy rsum \
        --judge-model openai:gpt-5.2 --judge-rate 0.2

Report (aggregate every run file into the paper tables):
    python -m locosql.eval.cli report results/raw/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from ..datasets import load
from ..db import REPO_ROOT, db_exists
from ..llm import USAGE, get_llm
from .metrics import aggregate
from .runner import RunConfig, run

RAW = REPO_ROOT / "results" / "raw"
TABLES = REPO_ROOT / "results" / "tables"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def cmd_run(a: argparse.Namespace) -> None:
    dialogues = load(a.dataset)
    if a.split:
        dialogues = [d for d in dialogues if d.meta.get("split") == a.split]
    dialogues = [d for d in dialogues if d.db_id and db_exists(d.db_id)]
    if a.limit:
        dialogues = dialogues[: a.limit]
    parser = get_llm(a.model)
    aux = get_llm(a.aux_model) if a.aux_model else parser
    judge = get_llm(a.judge_model) if a.judge_model else None
    cfg = RunConfig(strategy=a.strategy, history=a.history, judge_rate=a.judge_rate, max_turns=a.max_turns,
                    results=a.results, result_rows=a.result_rows)
    name = Path(a.dataset).stem if a.dataset.endswith(".jsonl") else a.dataset
    tag = (f"{name}{'-' + a.split if a.split else ''}__{_slug(a.model)}__{a.strategy}__{a.history}"
           + (f"__results{a.result_rows}" if a.results else ""))
    out = a.out or RAW / f"{tag}.jsonl"
    run(dialogues, parser, cfg, out, aux=aux, judge=judge, workers=a.workers)
    recs = [json.loads(l) for l in out.open()]
    summary = aggregate(recs)
    print(json.dumps(summary, indent=1))
    print(json.dumps(USAGE.summary(), indent=1))


def cmd_report(a: argparse.Namespace) -> None:
    rows = []
    for p in a.files:
        recs = [json.loads(l) for l in Path(p).open() if l.strip()]
        if not recs:
            continue
        parts = Path(p).stem.split("__")
        dataset, model, strategy, history = parts[:4]
        s = aggregate(recs)
        rows.append({"dataset": dataset, "model": model, "strategy": strategy, "history": history,
                     "results": parts[4] if len(parts) > 4 else "", **s})
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "eval_summary.json").write_text(json.dumps(rows, indent=1))
    flat = pd.json_normalize(rows, sep=" / ")
    main_cols = ["dataset", "model", "strategy", "history", "results", "n_sql_turns", "EX", "EX_ctx_dependent",
                 "EX_ctx_free", "EX_elliptical", "EX_explicit", "EX_return", "stale_filter_rate",
                 "stale_filter_rate_after_switch", "state_F1", "abstention_on_non_sql", "SCR",
                 "EX_tool_output_ref", "context_tokens_per_turn"]
    main = flat[[c for c in main_cols if c in flat]]
    (TABLES / "main_results.md").write_text(main.to_markdown(index=False))
    flat.to_csv(TABLES / "eval_summary.csv", index=False)
    print(main.to_markdown(index=False))


def cmd_estimate(a: argparse.Namespace) -> None:
    """Token and USD estimate for model x strategies x dataset, offline."""
    from ..generator.budget import Price, price_for
    from .estimate import Estimate, estimate_dialogue

    dialogues = load(a.dataset)
    if a.split:
        dialogues = [d for d in dialogues if d.meta.get("split") == a.split]
    missing = sorted({d.db_id for d in dialogues if d.db_id and not db_exists(d.db_id)})
    if missing:
        print(f"skipping dialogues on missing databases: {missing}")
    dialogues = [d for d in dialogues if d.db_id and db_exists(d.db_id)][: a.limit or None]
    price = Price(*a.price) if a.price else price_for(a.model)
    if price is None:
        raise SystemExit(f"no built-in price for {a.model}: pass --price INPUT OUTPUT CACHED_INPUT (USD per 1M)")
    total = total_nc = 0.0
    print(f"{a.dataset}: {len(dialogues)} dialogues, {sum(len(d) for d in dialogues)} turns, model {a.model}")
    for strategy in a.strategies:
        for results in ([False, True] if a.results == "both" else [a.results == "yes"]):
            e = Estimate()
            for d in dialogues:
                x = estimate_dialogue(d, strategy, results, a.result_rows, max_turns=a.max_turns)
                e.calls += x.calls
                e.input_tokens += x.input_tokens
                e.cached_input_tokens += x.cached_input_tokens
                e.output_tokens += x.output_tokens
                e.max_prompt = max(e.max_prompt, x.max_prompt)
            c, nc = e.cost(price), e.cost(price, with_cache=False)
            total, total_nc = total + c, total_nc + nc
            print(f"  {strategy:<10} results={'yes' if results else 'no ':<3}  calls {e.calls:>6}  "
                  f"in {e.input_tokens / 1e6:6.2f}M (cached {e.cached_input_tokens / 1e6:5.2f}M)  "
                  f"out {e.output_tokens / 1e6:5.2f}M  max prompt {e.max_prompt:>7,}  ~${c:6.2f} (no cache ${nc:.2f})")
    print(f"  total ~${total:.2f} with prompt caching, ${total_nc:.2f} without")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--split", default=None, help="LoCoSQL split: dev/test")
    r.add_argument("--model", required=True, help="parser model, provider:model")
    r.add_argument("--strategy", default="full")
    r.add_argument("--aux-model", default=None, help="model for rsum/rewrite (default: the parser model)")
    r.add_argument("--judge-model", default=None)
    r.add_argument("--judge-rate", type=float, default=0.0)
    r.add_argument("--history", choices=["pred", "gold"], default="pred")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--max-turns", type=int, default=None)
    r.add_argument("--results", action="store_true", help="include each query's tool output in the history")
    r.add_argument("--result-rows", type=int, default=50)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", type=Path, default=None)
    r.set_defaults(fn=cmd_run)
    es = sub.add_parser("estimate", help="offline token/USD estimate for a set of runs")
    es.add_argument("--dataset", required=True)
    es.add_argument("--split", default=None)
    es.add_argument("--model", default="openai:gpt-5.4-mini")
    es.add_argument("--price", type=float, nargs=3, default=None, metavar=("IN", "OUT", "CACHED_IN"))
    es.add_argument("--strategies", nargs="+", default=["none", "window-4", "full", "rsum", "oracle"])
    es.add_argument("--results", choices=["no", "yes", "both"], default="both")
    es.add_argument("--result-rows", type=int, default=50)
    es.add_argument("--limit", type=int, default=None)
    es.add_argument("--max-turns", type=int, default=None)
    es.set_defaults(fn=cmd_estimate)
    rep = sub.add_parser("report")
    rep.add_argument("files", nargs="+")
    rep.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
