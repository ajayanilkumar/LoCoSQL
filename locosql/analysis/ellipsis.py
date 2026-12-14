"""Ellipsis density across datasets with one LLM classifier (calibrate it on human labels first).

    python -m locosql.analysis.ellipsis --model openai:gpt-5-mini --datasets locosql_v1 sparc_dev cosql_dev \
        mmsql_test --per-dataset 400

A turn is *elliptical* when the user utterance cannot be understood on its own: it relies on earlier turns
through pronouns, demonstratives ("those", "that list"), omitted constraints ("only 2024"), or references
like "again" / "as before". Writes results/tables/ellipsis_density.{json,md} and per-turn labels.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from ..datasets import load
from ..db import REPO_ROOT
from ..llm import get_llm

PROMPT = """Here is the start of a conversation between a data analyst and a SQL assistant, followed by the \
analyst's latest message.

Earlier messages from the analyst:
{history}

Latest message: "{utterance}"

Is the latest message ELLIPTICAL, i.e. can it NOT be fully understood without the earlier messages \
(it uses pronouns or demonstratives that refer back, omits constraints that must be inherited, or says \
"again", "as before", "same", "instead", etc.)? A message that is fully self-contained is not elliptical."""


class EllipsisOut(BaseModel):
    elliptical: bool


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", nargs="+", default=["locosql_v1", "sparc_dev", "cosql_dev", "mmsql_test"])
    ap.add_argument("--per-dataset", type=int, default=400)
    ap.add_argument("--history-turns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    llm = get_llm(args.model)
    out_dir = REPO_ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, labels = [], []
    for name in args.datasets:
        dl = load(name)
        cand = [(d, t) for d in dl for t in range(1, len(d)) if d.sqls[t] is not None]
        random.Random(args.seed).shuffle(cand)
        n = pos = 0
        for d, t in cand[: args.per_dataset]:
            hist = "\n".join(f"- {u}" for u in d.utterances[max(0, t - args.history_turns):t])
            r = llm.generate(PROMPT.format(history=hist, utterance=d.utterances[t]), schema=EllipsisOut,
                             temperature=0, max_tokens=2000)
            n += 1
            pos += r.parsed.elliptical
            gold = d.turn_meta[t].get("has_elliptical_ref") if d.turn_meta else None
            labels.append({"dataset": name, "dialogue_id": d.id, "turn": t, "utterance": d.utterances[t],
                           "pred": r.parsed.elliptical, "label": gold})
        rows.append({"dataset": name, "n": n, "elliptical %": round(100 * pos / max(n, 1), 1)})
        print(rows[-1])
    lab = pd.DataFrame(labels)
    cal = lab[lab.label.notna()]
    if len(cal):
        acc = float((cal.pred == cal.label.astype(bool)).mean())
        rows.append({"dataset": "classifier vs LoCoSQL labels (accuracy)", "n": len(cal),
                     "elliptical %": round(100 * acc, 1)})
    (out_dir / "ellipsis_density.json").write_text(json.dumps(rows, indent=1))
    (out_dir / "ellipsis_density.md").write_text(pd.DataFrame(rows).to_markdown(index=False))
    lab.to_json(REPO_ROOT / "results" / "raw" / "ellipsis_labels.jsonl", orient="records", lines=True)


if __name__ == "__main__":
    main()
