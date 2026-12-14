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
from ..db import REPO_ROOT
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
    dialogues = [d for d in dialogues if d.db_id]
    if a.limit:
        dialogues = dialogues[: a.limit]
    parser = get_llm(a.model)
    aux = get_llm(a.aux_model) if a.aux_model else parser
    judge = get_llm(a.judge_model) if a.judge_model else None
    cfg = RunConfig(strategy=a.strategy, history=a.history, judge_rate=a.judge_rate, max_turns=a.max_turns)
    tag = f"{a.dataset}{'-' + a.split if a.split else ''}__{_slug(a.model)}__{a.strategy}__{a.history}"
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
        dataset, model, strategy, history = Path(p).stem.split("__")
        s = aggregate(recs)
        rows.append({"dataset": dataset, "model": model, "strategy": strategy, "history": history, **s})
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "eval_summary.json").write_text(json.dumps(rows, indent=1))
    flat = pd.json_normalize(rows, sep=" / ")
    main_cols = ["dataset", "model", "strategy", "history", "n_sql_turns", "EX", "EX_ctx_dependent",
                 "EX_ctx_free", "EX_elliptical", "EX_explicit", "EX_return", "stale_filter_rate",
                 "stale_filter_rate_after_switch", "state_F1", "abstention_on_non_sql", "SCR",
                 "context_tokens_per_turn"]
    main = flat[[c for c in main_cols if c in flat]]
    (TABLES / "main_results.md").write_text(main.to_markdown(index=False))
    flat.to_csv(TABLES / "eval_summary.csv", index=False)
    print(main.to_markdown(index=False))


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
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", type=Path, default=None)
    r.set_defaults(fn=cmd_run)
    rep = sub.add_parser("report")
    rep.add_argument("files", nargs="+")
    rep.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
