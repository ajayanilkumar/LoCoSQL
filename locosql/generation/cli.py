"""Command-line entry point for LoCoSQL generation.

Examples:
    # 300 conversations with OpenAI, 8 in parallel
    python -m locosql.generation.cli --model openai:gpt-5.2 --n 300 \
        --out data/locosql/v1/locosql_v1.jsonl --workers 8

    # any other provider
    python -m locosql.generation.cli --model anthropic:claude-sonnet-5-5 --n 20 --out /tmp/x.jsonl
    python -m locosql.generation.cli --model ollama:qwen3:32b --n 5 --out /tmp/x.jsonl
    python -m locosql.generation.cli --model compat:my-model --base-url http://host:8000/v1 --n 5 --out /tmp/x.jsonl

    # inspect skeletons only (no LLM calls)
    python -m locosql.generation.cli --plan-only --n 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from ..db import DEFAULT_DB_ROOT, Database, list_databases
from ..llm import USAGE, get_llm
from .generator import GenConfig, GenerationFailed, Generator, dumps
from .skeleton import Dials, eligible, plan_session


def db_split(db_id: str, dev_fraction: float) -> str:
    h = int(hashlib.md5(db_id.encode()).hexdigest(), 16) % 1000
    return "dev" if h < dev_fraction * 1000 else "test"


def parse_kv(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def build_jobs(args) -> list[dict]:
    rng = random.Random(args.seed)
    dbs = [d for d in list_databases(args.db_root) if not args.dbs or d in args.dbs]
    lengths = [int(x) for x in args.lengths.split(",")]
    elig_cache: dict[tuple[str, int], bool] = {}
    pools = {}
    for L in lengths:
        nthreads = Dials(num_turns=L).resolved().num_threads
        pools[L] = [d for d in dbs if elig_cache.setdefault((d, L), eligible(Database(d, args.db_root), nthreads))]
        rng.shuffle(pools[L])
    cursors = {L: 0 for L in lengths}
    jobs = []
    for i in range(args.n):
        L = lengths[i % len(lengths)] if args.balanced else rng.choice(lengths)
        pool = pools[L]
        db = pool[cursors[L] % len(pool)]  # cycle through DBs for coverage
        cursors[L] += 1
        dials = Dials(num_turns=L, chitchat_rate=args.chitchat_rate, ellipsis_rate=args.ellipsis_rate,
                      join_rate=args.join_rate)
        jobs.append({"conversation_id": f"LoCoSQL_{args.id_prefix}{i:04d}", "db_id": db, "dials": dials,
                     "seed": args.seed * 100003 + i, "split": db_split(db, args.dev_fraction)})
    return jobs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai:gpt-5.2", help="provider:model (see locosql.llm)")
    ap.add_argument("--base-url", default=None, help="override base URL for OpenAI-compatible providers")
    ap.add_argument("--llm-kw", nargs="*", default=[], help="extra provider kwargs, e.g. reasoning_effort=medium")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/locosql/v1/locosql_v1.jsonl"))
    ap.add_argument("--db-root", type=Path, default=DEFAULT_DB_ROOT)
    ap.add_argument("--dbs", nargs="*", default=None, help="restrict to these db_ids")
    ap.add_argument("--lengths", default="20,30,40,50")
    ap.add_argument("--balanced", action="store_true", help="cycle lengths instead of sampling")
    ap.add_argument("--chitchat-rate", type=float, default=0.1)
    ap.add_argument("--ellipsis-rate", type=float, default=0.55)
    ap.add_argument("--join-rate", type=float, default=0.5)
    ap.add_argument("--dev-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--id-prefix", default="", help="prefix inside ids, e.g. 'g2_' for a second generator")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--plan-only", action="store_true", help="print skeletons and exit (no LLM calls)")
    args = ap.parse_args(argv)

    jobs = build_jobs(args)
    if args.plan_only:
        for j in jobs:
            sk = plan_session(Database(j["db_id"], args.db_root), random.Random(j["seed"]), j["dials"])
            print(json.dumps({"id": j["conversation_id"], "split": j["split"], **sk.to_dict()}, indent=1))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["conversation_id"] for l in args.out.open() if l.strip()}
    todo = [j for j in jobs if j["conversation_id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to generate with {args.model}", file=sys.stderr)

    kw = {"base_url": args.base_url} if args.base_url else {}
    llm = get_llm(args.model, **kw)
    gen = Generator(llm, GenConfig(chunk_size=args.chunk_size, temperature=args.temperature,
                                   llm_kwargs=parse_kv(args.llm_kw)), db_root=str(args.db_root))
    lock = threading.Lock()
    fail_path = args.out.with_suffix(".failures.jsonl")
    t0 = time.time()

    def run(job: dict) -> tuple[dict, str | None]:
        try:
            conv = gen.generate(job["conversation_id"], job["db_id"], job["dials"], job["seed"])
            conv["split"] = job["split"]
            return job, dumps(conv)
        except (GenerationFailed, Exception) as e:  # noqa: BLE001 - log and continue
            with lock, fail_path.open("a") as f:
                f.write(json.dumps({"conversation_id": job["conversation_id"], "db_id": job["db_id"],
                                    "error": f"{type(e).__name__}: {e}"[:2000]}) + "\n")
            return job, None

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, j) for j in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="conversations"):
            job, line = fut.result()
            if line:
                ok += 1
                with lock, args.out.open("a") as f:
                    f.write(line + "\n")

    meta = {"model": args.model, "args": {k: str(v) for k, v in vars(args).items()}, "generated": ok,
            "failed": len(todo) - ok, "minutes": round((time.time() - t0) / 60, 1), "usage": USAGE.summary()}
    meta_path = args.out.with_suffix(".meta.json")
    runs = json.loads(meta_path.read_text()) if meta_path.exists() else []
    meta_path.write_text(json.dumps(runs + [meta], indent=1))
    print(json.dumps(meta, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
