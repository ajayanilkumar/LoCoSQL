"""LoCoSQL generator command line. Only ``run`` calls an LLM API; everything else is offline.

    python -m locosql.generator.cli plan     --config locosql/generator/configs/gonogo_spider.yaml   # session plans
    python -m locosql.generator.cli preview  --config ... [--job 0] [--save prompt.md]        # exact prompt
    python -m locosql.generator.cli estimate --config ...                                     # tokens and USD
    python -m locosql.generator.cli run      --config ... [--set n=5 budget.max_usd=1]        # generate (paid)
    python -m locosql.generator.cli verify   data/locosql/v1/pilot.jsonl                      # re-execute gold
    python -m locosql.generator.cli schema                                                    # export JSON Schema
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..db import DEFAULT_DB_ROOT, Database, list_databases
from . import prompts
from .budget import Budget, BudgetExceeded
from .config import RunConfig, load_config
from .grounding import candidate_filters, format_filters, grounded_schema
from .pipeline import make_chunks
from .schemas import ChunkDraft, Conversation, TurnFix
from .skeleton import Dials, eligible, plan_session
from .verifier import Verifier

SCHEMA_DIR = Path(__file__).parent / "schema"


def db_split(db_id: str, dev_fraction: float) -> str:
    h = int(hashlib.md5(db_id.encode()).hexdigest(), 16) % 1000
    return "dev" if h < dev_fraction * 1000 else "test"


def build_jobs(cfg: RunConfig) -> list[dict]:
    """Deterministic list of (conversation_id, db, length, seed, split): the same config gives the same jobs."""
    rng = random.Random(cfg.seed)
    root = cfg.db_root or DEFAULT_DB_ROOT
    dbs = [d for d in list_databases(root) if not cfg.dbs or d in cfg.dbs]
    pools = {}
    for L in cfg.lengths:
        k = Dials(num_turns=L).resolved().num_threads
        pools[L] = [d for d in dbs if eligible(Database(d, root), k)]
        rng.shuffle(pools[L])
        if not pools[L]:
            raise SystemExit(f"no database has enough usable tables for {L}-turn sessions")
    cursors = {L: 0 for L in cfg.lengths}
    jobs = []
    for i in range(cfg.n):
        L = cfg.lengths[i % len(cfg.lengths)] if cfg.balanced else rng.choice(cfg.lengths)
        db = pools[L][cursors[L] % len(pools[L])]  # cycle through DBs for coverage
        cursors[L] += 1
        jobs.append({"conversation_id": f"LoCoSQL_{cfg.id_prefix}{i:04d}", "db_id": db,
                     "dials": cfg.dials.for_length(L), "seed": cfg.seed * 100003 + i,
                     "split": db_split(db, cfg.dev_fraction)})
    return jobs


# --------------------------------------------------------------------------------------
# Offline commands
# --------------------------------------------------------------------------------------
def _first_prompt(cfg: RunConfig, job: dict) -> tuple[str, int]:
    """Render the first chunk prompt of a job exactly as ``run`` would send it."""
    root = cfg.db_root or DEFAULT_DB_ROOT
    db = Database(job["db_id"], root)
    sk = plan_session(db, random.Random(job["seed"]), job["dials"])
    g = cfg.generation
    tables = sorted({t for th in sk.threads for t in th.tables})
    cands = {t: candidate_filters(db, t, limit=g.filters_per_table) for t in tables}
    chunk = make_chunks(sk.turns, g.chunk_size)[0]  # the first chunk never holds a tool-output reference
    text = prompts.chunk_prompt(sk=sk, schema_text=grounded_schema(db, tables, g.values_per_column),
                                filters_text="\n".join(f"{t}:\n{format_filters(cands[t])}" for t in tables),
                                history=[], chunk=chunk, conditioned_text="", full_results=g.full_results,
                                preview_rows=g.preview_rows)
    return text, len(sk.turns), len(make_chunks(sk.turns, g.chunk_size))


def _tokens(text: str) -> int:
    return math.ceil(len(text) / 3.8)  # rough; good enough for budgeting


# Per-turn constants for the estimate, from the Dec 2026 smoke runs (gpt-5.5, reasoning_effort=low):
# ~410 output tokens per turn including repairs; history grows ~150 prompt tokens per turn with results;
# repairs and retries add ~30% input.
OUT_PER_TURN, HIST_PER_TURN, RETRY_OVERHEAD = 410, 150, 1.3


def estimate_job(cfg: RunConfig, job: dict) -> tuple[int, int]:
    base, L, n_chunks = _first_prompt(cfg, job)
    base_tokens = _tokens(prompts.system()) + _tokens(base)
    # chunks start on average at evenly spaced positions; history grows ~HIST_PER_TURN per earlier turn
    inp = sum(base_tokens + HIST_PER_TURN * (k * L // n_chunks) for k in range(n_chunks))
    return int(inp * RETRY_OVERHEAD), OUT_PER_TURN * L


def cmd_plan(cfg: RunConfig, args) -> None:
    root = cfg.db_root or DEFAULT_DB_ROOT
    for j in build_jobs(cfg)[:args.limit]:
        sk = plan_session(Database(j["db_id"], root), random.Random(j["seed"]), j["dials"])
        print(f"\n== {j['conversation_id']}  db={j['db_id']}  split={j['split']}  turns={len(sk.turns)}")
        for i, th in enumerate(sk.threads):
            print(f"   thread {i}: {', '.join(th.tables)}" + (f"  (join {th.join_on})" if th.join_on else ""))
        for s in sk.turns:
            print("   " + prompts.describe_spec(s, sk))


def cmd_preview(cfg: RunConfig, args) -> None:
    job = build_jobs(cfg)[args.job]
    text, _, _ = _first_prompt(cfg, job)
    full = f"### SYSTEM\n{prompts.system()}\n\n### USER\n{text}\n\n### RESPONSE SCHEMA\n" + \
        json.dumps(ChunkDraft.model_json_schema(), indent=1)
    if args.save:
        Path(args.save).write_text(full)
        print(f"wrote {args.save}", file=sys.stderr)
    else:
        print(full)
    print(f"[{job['conversation_id']} db={job['db_id']}] first prompt ~{_tokens(full)} tokens", file=sys.stderr)


def cmd_estimate(cfg: RunConfig, args) -> None:
    jobs = build_jobs(cfg)
    price = cfg.price()
    tot_in = tot_out = 0
    by_len: dict[int, list[tuple[int, int]]] = {}
    for j in jobs:
        i, o = estimate_job(cfg, j)
        tot_in, tot_out = tot_in + i, tot_out + o
        by_len.setdefault(j["dials"].num_turns, []).append((i, o))
    print(f"model {cfg.model}  conversations {len(jobs)}")
    for L in sorted(by_len):
        xs = by_len[L]
        mi, mo = sum(x for x, _ in xs) / len(xs), sum(y for _, y in xs) / len(xs)
        usd = f"  ~${price.cost(mi, mo):.3f}/conversation" if price else ""
        print(f"  {L:>2} turns x{len(xs):<4} ~{mi / 1e3:.0f}k in / {mo / 1e3:.0f}k out per conversation{usd}")
    print(f"  total ~{tot_in / 1e6:.2f}M in / {tot_out / 1e6:.2f}M out", end="")
    print(f"  ~${price.cost(tot_in, tot_out):.2f}" if price else "  (no price for this model: set "
          "budget.price_per_mtok)")
    if cfg.budget.max_usd is not None:
        print(f"  budget cap ${cfg.budget.max_usd:.2f}: generation stops before crossing it")
    print("Rough estimate from smoke-run constants; reasoning effort and repair rates move it a lot. "
          "Run a small pilot and read *.meta.json for real numbers.")


def cmd_schema(_cfg, _args) -> None:
    SCHEMA_DIR.mkdir(exist_ok=True)
    for name, model in {"conversation": Conversation, "llm_chunk_reply": ChunkDraft, "llm_repair_reply": TurnFix}.items():
        p = SCHEMA_DIR / f"{name}.schema.json"
        p.write_text(json.dumps(model.model_json_schema(), indent=1) + "\n")
        print(f"wrote {p}")


def cmd_verify(cfg: RunConfig, args) -> None:
    """Re-execute every gold query of a generated file: non-empty, same result hash, result refs present."""
    root = args.db_root or cfg.db_root or DEFAULT_DB_ROOT
    n = bad = 0
    codes: dict[str, int] = {}
    for line in Path(args.file).open():
        if not line.strip():
            continue
        conv = json.loads(line)
        v = Verifier(Database(conv["db_id"], root))
        for t in conv["turns"]:
            if t["is_chitchat"]:
                continue
            n += 1
            out, err = v.run(t["sql_query"])
            code = "exec_error" if out is None else "empty_result" if err else \
                "hash_mismatch" if t.get("result") and out.hash != t["result"]["hash"] else None
            for ref in t.get("tool_output_references", []):
                if code is None and str(ref["value"]).lower() not in t["sql_query"].lower():
                    code = "tool_ref_missing"
            if code:
                bad += 1
                codes[code] = codes.get(code, 0) + 1
                if args.show:
                    print(f"{conv['conversation_id']}[{t['turn_index']}] {code}: {t['sql_query'][:120]}")
    print(f"{n} SQL turns, {n - bad} pass ({100 * (n - bad) / max(n, 1):.1f}%)", codes or "")
    stats = [json.loads(x).get("stats") for x in Path(args.file).open() if x.strip()]
    stats = [s for s in stats if s]
    if stats:
        toks = sorted(s["total_tokens"] for s in stats)
        refs = sum(s["num_tool_output_references"] for s in stats)
        print(f"context with tool outputs: median {toks[len(toks) // 2]:,} tokens, max {toks[-1]:,}; "
              f"{sum(t >= 10_000 for t in toks)}/{len(toks)} conversations >= 10k tokens; "
              f"{refs} tool-output references, max distance {max(s['max_reference_distance'] for s in stats)}")


# --------------------------------------------------------------------------------------
# Paid command
# --------------------------------------------------------------------------------------
def cmd_run(cfg: RunConfig, args) -> None:
    from ..llm import USAGE, get_llm
    from .pipeline import GenerationFailed, Generator, dumps

    jobs = build_jobs(cfg)
    out = cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["conversation_id"] for x in out.open() if x.strip()} if out.exists() else set()
    todo = [j for j in jobs if j["conversation_id"] not in done]
    budget = Budget(cfg.budget.max_usd, cfg.price())
    print(f"{len(done)} already done, {len(todo)} to generate with {cfg.model}"
          + (f", cap ${cfg.budget.max_usd:.2f}" if cfg.budget.max_usd is not None else ""), file=sys.stderr)

    kw = {"base_url": cfg.base_url} if cfg.base_url else {}
    gen = Generator(get_llm(cfg.model, **kw), cfg.generation.to_gen_config(cfg.llm_kwargs),
                    db_root=str(cfg.db_root or DEFAULT_DB_ROOT), budget=budget)
    lock = threading.Lock()
    fail_path = out.with_suffix(".failures.jsonl")
    costs: list[float] = []
    stopped = threading.Event()
    t0 = time.time()

    def work(job: dict) -> str | None:
        if stopped.is_set():
            return None
        expected = (sum(costs) / len(costs)) if costs else (cfg.price().cost(*estimate_job(cfg, job))
                                                            if cfg.price() else 0.0)
        if not budget.fits(expected):
            stopped.set()
            return None
        try:
            conv = gen.generate(job["conversation_id"], job["db_id"], job["dials"], job["seed"])
        except BudgetExceeded:
            stopped.set()
            return None
        except (GenerationFailed, Exception) as e:  # noqa: BLE001 - log and continue
            with lock, fail_path.open("a") as f:
                f.write(json.dumps({"conversation_id": job["conversation_id"], "db_id": job["db_id"],
                                    "error": f"{type(e).__name__}: {e}"[:2000]}) + "\n")
            return None
        conv["split"] = job["split"]
        with lock:
            costs.append(conv["generator"]["usage"].get("cost_usd") or 0.0)
        return dumps(conv)

    ok = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for fut in as_completed(futs):
            line = fut.result()
            if line:
                ok += 1
                with lock, out.open("a") as f:
                    f.write(line + "\n")
                print(f"  {ok}/{len(todo)} done, spent ${budget.spent:.2f}", file=sys.stderr)

    meta = {"model": cfg.model, "config": json.loads(cfg.model_dump_json()), "generated": ok,
            "not_generated": len(todo) - ok, "stopped_by_budget": stopped.is_set(),
            "spent_usd": round(budget.spent, 4), "minutes": round((time.time() - t0) / 60, 1),
            "usage": USAGE.summary()}
    meta_path = out.with_suffix(".meta.json")
    runs = json.loads(meta_path.read_text()) if meta_path.exists() else []
    meta_path.write_text(json.dumps(runs + [meta], indent=1))
    print(json.dumps(meta, indent=1), file=sys.stderr)


# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help_: str):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", type=Path, default=None, help="run config YAML (default: built-in defaults)")
        p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config keys")
        p.set_defaults(fn=fn)
        return p

    add("plan", cmd_plan, "print session plans (no API calls)").add_argument("--limit", type=int, default=3)
    p = add("preview", cmd_preview, "render the exact first prompt of a job (no API calls)")
    p.add_argument("--job", type=int, default=0)
    p.add_argument("--save", default=None)
    add("estimate", cmd_estimate, "estimate tokens and cost of a config (no API calls)")
    add("run", cmd_run, "generate conversations (calls the LLM API)")
    add("schema", cmd_schema, "export JSON Schemas of the API replies and the dataset record")
    p = add("verify", cmd_verify, "re-execute the gold SQL of a generated file (no API calls)")
    p.add_argument("file")
    p.add_argument("--db-root", type=Path, default=None)
    p.add_argument("--show", action="store_true", help="print each failing turn")
    args = ap.parse_args(argv)
    args.fn(load_config(args.config, args.set), args)


if __name__ == "__main__":
    main()
