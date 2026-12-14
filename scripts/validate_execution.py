"""Execution audit of LoCoSQL gold SQL against the Spider/CoSQL SQLite databases.

Usage:
    python scripts/validate_execution.py --db-root /path/to/cosql_dataset/database [--data dataset_generation/LoCoSQL.jsonl]

Reports, for every non-chitchat turn:
  * whether the database exists locally,
  * whether the gold SQL executes,
  * whether it returns an empty result (empty gold makes execution accuracy trivially satisfiable),
  * how many `col = 'literal'` string constants do not occur anywhere in the database (value hallucination).
Writes per-turn results to --out (JSONL) so bad turns can be repaired or filtered.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EQ_LITERAL = re.compile(r"=\s*'([^']+)'")


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    return con


def value_blob(con: sqlite3.Connection, max_rows: int = 5000) -> str:
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    vals = []
    for tb in tables:
        for row in con.execute(f'SELECT * FROM "{tb}" LIMIT {max_rows}'):
            vals.extend(str(v) for v in row)
    return " ".join(vals).lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-root", required=True, type=Path)
    ap.add_argument("--data", default=ROOT / "data" / "locosql" / "v0" / "LoCoSQL.jsonl", type=Path)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args()

    convs = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    rows, missing_dbs = [], set()
    for c in convs:
        db_path = args.db_root / c["db_id"] / f"{c['db_id']}.sqlite"
        if not db_path.exists():
            missing_dbs.add(c["db_id"])
        con = connect(db_path) if db_path.exists() else None
        blob = value_blob(con) if con else ""
        for t in c["turns"]:
            if t["is_chitchat"]:
                continue
            rec = {"conversation_id": c["conversation_id"], "turn_index": t["turn_index"], "db_id": c["db_id"],
                   "db_found": con is not None, "executes": None, "empty": None, "error": None,
                   "absent_literals": []}
            if con is not None:
                try:
                    rec["executes"] = True
                    rec["empty"] = not con.execute(t["sql_query"]).fetchmany(1)
                except Exception as e:  # noqa: BLE001 - report any sqlite failure
                    rec["executes"], rec["error"] = False, str(e)
                rec["absent_literals"] = [v for v in EQ_LITERAL.findall(t["sql_query"]) if v.lower() not in blob]
            rows.append(rec)

    found = [r for r in rows if r["db_found"]]
    ok = [r for r in found if r["executes"]]
    lits = sum(len(EQ_LITERAL.findall(t["sql_query"])) for c in convs for t in c["turns"]
               if not t["is_chitchat"] and c["db_id"] not in missing_dbs)
    absent = sum(len(r["absent_literals"]) for r in found)
    print(f"SQL turns: {len(rows)}  (db missing locally: {len(rows) - len(found)}; dbs: {sorted(missing_dbs)})")
    print(f"Executes:  {len(ok)}/{len(found)} ({100 * len(ok) / max(len(found), 1):.1f}%)")
    print(f"Empty gold result: {sum(r['empty'] for r in ok)}/{len(ok)} ({100 * sum(r['empty'] for r in ok) / max(len(ok), 1):.1f}%)")
    print(f"Equality string literals absent from DB: {absent}/{lits} ({100 * absent / max(lits, 1):.1f}%)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Per-turn audit written to {args.out}")


if __name__ == "__main__":
    main()
