"""Corpus statistics for LoCoSQL.

Usage:
    python scripts/dataset_stats.py [path/to/LoCoSQL.jsonl]

Reports the numbers used in the README / paper (Table: dataset statistics):
conversation length, chitchat and ellipsis rates, required-context size,
context distance (how many turns back a required atom was introduced),
topic (table) switches, and SQL clause coverage.
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "locosql" / "v0" / "LoCoSQL.jsonl"
TABLE_REF = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z_*]")
SQL_CLAUSES = ["JOIN", "GROUP BY", "ORDER BY", "HAVING", "LIMIT", "(SELECT", "INTERSECT", "UNION", "EXCEPT"]


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atoms(turn: dict) -> list[str]:
    a = turn["ground_truth_atoms"]
    return a["entities"] + a["logic"]


def tables_of(turn: dict) -> set[str]:
    out: set[str] = set()
    for atom in atoms(turn):
        out.update(m.lower() for m in TABLE_REF.findall(atom))
        if "." not in atom and "(" not in atom and " " not in atom:
            out.add(atom.lower())  # bare table entity, e.g. "sales"
    return out


def main(path: Path) -> None:
    convs = load(path)
    turns = [t for c in convs for t in c["turns"]]
    sql_turns = [t for t in turns if not t["is_chitchat"]]
    lengths = [len(c["turns"]) for c in convs]

    switches, tables_seen, distances = [], [], []
    for c in convs:
        prev, n_switch, seen, intro = None, 0, set(), {}
        for i, t in enumerate(c["turns"]):
            for a in t["required_context"]:
                if a in intro:
                    distances.append(i - intro[a])
            for a in atoms(t):
                intro[a] = i
            if t["is_chitchat"]:
                continue
            tb = tables_of(t)
            seen |= tb
            if prev is not None and tb and not (tb & prev):
                n_switch += 1
            if tb:
                prev = tb
        switches.append(n_switch)
        tables_seen.append(len(seen))

    rc = [len(t["required_context"]) for t in sql_turns]
    sqls = [t["sql_query"].upper() for t in sql_turns]

    print(f"File: {path}")
    print(f"Conversations:            {len(convs)}")
    print(f"Databases (unique):       {len({c['db_id'] for c in convs})}")
    print(f"Turns (total):            {len(turns)}")
    print(f"Turns/conv:               mean {st.mean(lengths):.1f}  dist {dict(sorted(Counter(lengths).items()))}")
    print(f"Words/user utterance:     {st.mean(len(t['user_query'].split()) for t in turns):.2f}")
    print(f"Chitchat turns:           {sum(t['is_chitchat'] for t in turns)} ({100*st.mean(t['is_chitchat'] for t in turns):.1f}%)")
    print(f"Elliptical turns:         {sum(t['has_elliptical_ref'] for t in turns)} ({100*st.mean(t['has_elliptical_ref'] for t in turns):.1f}%)")
    print(f"Required ctx atoms/turn:  mean {st.mean(rc):.2f}  max {max(rc)}  zero-ctx turns {sum(x == 0 for x in rc)}")
    print(f"Context distance (turns): mean {st.mean(distances):.2f}  median {st.median(distances)}  "
          f">=5: {100*st.mean(d >= 5 for d in distances):.1f}%  >=10: {100*st.mean(d >= 10 for d in distances):.1f}%  max {max(distances)}")
    print(f"Topic switches/conv:      {st.mean(switches):.2f}")
    print(f"Tables touched/conv:      {st.mean(tables_seen):.2f}")
    print(f"SQL tokens/query:         {st.mean(len(s.split()) for s in sqls):.1f}")
    print("SQL clause coverage:      " + "  ".join(f"{k} {100*st.mean(k in s for s in sqls):.1f}%" for k in SQL_CLAUSES))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
