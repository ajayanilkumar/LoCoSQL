import json
import re

import pytest

from locosql import llm as L
from locosql.db import DEFAULT_DB_ROOT
from locosql.generation.generator import GenConfig, Generator
from locosql.generation.skeleton import Dials

pytestmark = pytest.mark.skipif(not (DEFAULT_DB_ROOT / "world_1").exists(), reason="CoSQL DBs not downloaded")


class ScriptedLLM(L.LLM):
    """Answers chunk prompts with simple valid SQL; the first SQL turn is invalid to exercise repair."""
    provider = "scripted"

    def __init__(self):
        super().__init__("m", use_cache=False)
        self.bad_once = True
        self.calls = 0

    def _call(self, messages, system, schema, temperature, max_tokens, **kw):
        self.calls += 1
        prompt = messages[-1]["content"]
        if schema.__name__ == "RepairOut":
            table = re.search(r"Plan: \[\d+\] \w+ \| thread \d+ \(tables: (\w+)", prompt).group(1)
            return L.LLMResponse(text=json.dumps({"user_query": "fixed", "sql_query": f"SELECT * FROM {table}",
                                                  "has_elliptical_ref": False, "required_context": []}))
        turns = []
        for m in re.finditer(r"^\[(\d+)\] (\w+)(?: \| thread \d+ \(tables: (\w+))?", prompt.split("# Write the next")[1], re.M):
            idx, typ, table = int(m.group(1)), m.group(2), m.group(3)
            sql = "" if typ == "chitchat" else f"SELECT * FROM {table}"
            if sql and self.bad_once:
                sql, self.bad_once = "Based on the schema, here is SQL", False
            turns.append({"turn_index": idx, "user_query": f"u{idx}", "sql_query": sql,
                          "has_elliptical_ref": False, "required_context": []})
        return L.LLMResponse(text=json.dumps({"turns": turns}))


def test_generate_end_to_end():
    gen = Generator(ScriptedLLM(), GenConfig(chunk_size=8))
    conv = gen.generate("t0", "world_1", Dials(num_turns=20), seed=3)
    turns = conv["turns"]
    assert len(turns) == 20 and [t["turn_index"] for t in turns] == list(range(20))
    assert conv["generator"]["repairs"] == 1
    sql_turns = [t for t in turns if not t["is_chitchat"]]
    assert all(t["result"]["num_rows"] > 0 for t in sql_turns)
    assert all(t["sql_query"] == "" for t in turns if t["is_chitchat"])
    assert any(t["turn_type"] == "return" and t["return_to_turn"] is not None for t in turns)
