import json
import re

import pytest

from locosql import llm as L
from locosql.datasets import load
from locosql.db import DEFAULT_DB_ROOT
from locosql.eval.metrics import aggregate, atom_recoverable, scr
from locosql.eval.runner import RunConfig, run_dialogue

pytestmark = pytest.mark.skipif(not (DEFAULT_DB_ROOT / "world_1").exists(), reason="CoSQL DBs not downloaded")


class OracleParser(L.LLM):
    """Returns the gold SQL for the latest message (looked up by utterance)."""
    provider = "oracle"

    def __init__(self, gold: dict[str, str]):
        super().__init__("m", use_cache=False)
        self.gold = gold

    def _call(self, messages, system, schema, temperature, max_tokens, **kw):
        q = messages[-1]["content"].split("Latest message from the analyst: ")[1].split("\n\nReturn JSON")[0]
        return L.LLMResponse(text=json.dumps({"sql": self.gold.get(q) or ""}))


class ParrotParser(L.LLM):
    """Repeats the most recent SQL in the context (models a system that never updates its state)."""
    provider = "parrot"

    def __init__(self):
        super().__init__("m", use_cache=False)

    def _call(self, messages, system, schema, temperature, max_tokens, **kw):
        sqls = re.findall(r"^    SQL: (.+)$", messages[-1]["content"], re.M)
        return L.LLMResponse(text=json.dumps({"sql": sqls[-1] if sqls else "SELECT 1"}))


class EchoMemory(L.LLM):
    """Recursive-summary model that appends every SQL to the memory verbatim."""
    provider = "echo"

    def __init__(self):
        super().__init__("m", use_cache=False)

    def _call(self, messages, system, schema, temperature, max_tokens, **kw):
        p = messages[-1]["content"]
        mem = p.split("Current memory:\n")[1].split("\n\nNew exchange:")[0]
        sql = p.split("SQL: ")[-1].split("\n\nReturn the updated memory")[0]
        return L.LLMResponse(text=(mem if mem != "(empty)" else "") + "\n" + sql)


def _dialogues():
    ds = [d for d in load("locosql_v0") if (DEFAULT_DB_ROOT / d.db_id).exists()]
    return ds[:2]


def test_oracle_parser_is_perfect_and_never_stale():
    recs = []
    for d in _dialogues():
        gold = {u: s for u, s in zip(d.utterances, d.sqls) if s}
        recs += run_dialogue(d, OracleParser(gold), RunConfig("window-2", max_turns=20))
    s = aggregate(recs)
    assert s["EX"] == 100.0 and s["stale_filter_rate"] == 0.0 and s["abstention_on_non_sql"] == 100.0


def test_parrot_parser_carries_stale_filters():
    recs = []
    for d in _dialogues():
        recs += run_dialogue(d, ParrotParser(), RunConfig("full", history="gold", max_turns=30))
    s = aggregate(recs)
    assert s["stale_filter_rate_after_switch"] > 0 and s["EX"] < 50


def test_rsum_records_scr():
    d = _dialogues()[0]
    gold = {u: s for u, s in zip(d.utterances, d.sqls) if s}
    recs = run_dialogue(d, OracleParser(gold), RunConfig("rsum", max_turns=15), aux=EchoMemory())
    vals = [r["scr"] for r in recs if r.get("scr") is not None]
    assert vals and sum(vals) / len(vals) > 0.8


def test_atom_recoverable():
    assert atom_recoverable("where:sales.region = 'west'", "Filter: region is West")
    assert not atom_recoverable("where:sales.region = 'west'", "Looking at sales by year")
    assert scr([], "x") is None
