"""Table 1: dataset-level statistics computed uniformly for LoCoSQL and comparison datasets.

    python -m locosql.analysis.dataset_metrics --datasets locosql_v0 locosql_v1 sparc_dev cosql_dev \
        cosql_full mmsql_test lic_sql bird_interact_lite locomo --execute

All SQL-state metrics use the same deterministic definitions (locosql.state): a turn is
context-dependent when it needs an atom from an earlier turn that its utterance does not restate;
dependency distance is measured in turns back to the atom's origin. Writes
results/tables/dataset_comparison.{csv,md,json}.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..atoms import kind
from ..datasets import Dialogue, load
from ..db import REPO_ROOT, Database
from ..state import analyze

OUT = REPO_ROOT / "results" / "tables"

# Numbers reported in papers for datasets we cannot (yet) recompute. † = verify against the PDF.
REPORTED = [
    {"dataset": "CHASE† (Guo et al., 2021)", "dialogues": 5459, "turns": 17940, "turns/dial": 3.3,
     "note": "Chinese; reported"},
    {"dataset": "EnterpriseMem-Bench† (2026)", "dialogues": 300, "turns": 1400, "turns/dial": 4.7,
     "note": "reported; no public release found"},
    {"dataset": "DySQL-Bench† (2026)", "dialogues": 1072, "note": "dynamic user simulator; reported"},
]


def _schema(db_id: str | None, cache: dict) -> dict | None:
    if db_id is None:
        return None
    if db_id not in cache:
        try:
            cache[db_id] = Database(db_id).column_map()
        except FileNotFoundError:
            cache[db_id] = None
    return cache[db_id]


def dataset_stats(name: str, dialogues: list[Dialogue], execute: bool = False) -> dict:
    schema_cache: dict = {}
    turns = sum(len(d) for d in dialogues)
    lens = np.array([len(d) for d in dialogues])
    sql_turns = parsed = dep = n_switch = n_return = 0
    dists: list[int] = []
    ret_dists: list[int] = []
    state_sizes: list[int] = []
    kinds = Counter()
    empty = executed = exec_fail = 0
    words = [len(u.split()) for d in dialogues for u in d.utterances]
    has_sql = any(s for d in dialogues for s in d.sqls)
    multi_sql = any(sum(s is not None for s in d.sqls) > 1 for d in dialogues)
    for d in dialogues:
        schema = _schema(d.db_id, schema_cache)
        if not has_sql:
            continue
        states = analyze(d.utterances, d.sqls, schema)
        db = Database(d.db_id) if (execute and schema is not None) else None
        for st, sql in zip(states, d.sqls):
            if not st.is_sql:
                continue
            sql_turns += 1
            parsed += st.parsed
            dep += st.context_dependent
            dists += st.distances
            n_switch += st.switch
            n_return += st.is_return
            if st.is_return:
                ret_dists.append(st.return_distance)
            state_sizes.append(sum(1 for a in st.atoms if kind(a) != "table"))
            kinds.update({kind(a) for a in st.atoms})
            if db is not None:
                r = db.execute(sql)
                executed += 1
                exec_fail += not r.ok
                empty += r.ok and r.empty
    pct = lambda x, n: round(100 * x / n, 1) if n else None  # noqa: E731
    row = {
        "dataset": name,
        "dialogues": len(dialogues),
        "turns": turns,
        "turns/dial": round(float(lens.mean()), 2),
        "max turns": int(lens.max()),
        "words/utt": round(float(np.mean(words)), 1),
        "non-SQL turn %": pct(turns - sql_turns, turns) if has_sql else None,
    }
    if multi_sql:
        n_dep = len(dists)
        row.update({
            "SQL parsed %": pct(parsed, sql_turns),
            "ctx-dependent %": pct(dep, sql_turns),
            "dep. dist mean": round(float(np.mean(dists)), 2) if dists else 0,
            "dep. dist p90": float(np.percentile(dists, 90)) if dists else 0,
            "dep. dist max": int(max(dists)) if dists else 0,
            "deps >=5 %": pct(sum(x >= 5 for x in dists), n_dep),
            "deps >=10 %": pct(sum(x >= 10 for x in dists), n_dep),
            "switches/dial": round(n_switch / len(dialogues), 2),
            "returns/dial": round(n_return / len(dialogues), 2),
            "return dist mean": round(float(np.mean(ret_dists)), 1) if ret_dists else None,
            "state atoms/turn": round(float(np.mean(state_sizes)), 2),
            "JOIN %": pct(kinds["join"], sql_turns),
            "GROUP %": pct(kinds["group"], sql_turns),
            "nested/setop %": None,
        })
    if execute and executed:
        row.update({"gold exec fail %": pct(exec_fail, executed), "gold empty %": pct(empty, executed - exec_fail)})
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["locosql_v0", "sparc_dev", "cosql_dev", "cosql_full",
                                                       "mmsql_test", "lic_sql", "bird_interact_lite", "locomo"])
    ap.add_argument("--execute", action="store_true", help="execute gold SQL (empty-result / failure rates)")
    ap.add_argument("--out", type=Path, default=OUT / "dataset_comparison")
    args = ap.parse_args(argv)
    rows = []
    for name in args.datasets:
        try:
            dl = load(name)
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        rows.append(dataset_stats(dl[0].source if dl else name, dl, execute=args.execute))
        print(json.dumps(rows[-1]))
    rows += REPORTED
    df = pd.DataFrame(rows).drop(columns=["nested/setop %"], errors="ignore")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_suffix(".csv"), index=False)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    args.out.with_suffix(".md").write_text(df.to_markdown(index=False))
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
