"""Offline tests of the generator: grounding, verifier, prompts, config, budget and a scripted end-to-end run."""

import json
import re
from pathlib import Path

import pytest

from locosql import llm as L
from locosql.db import DEFAULT_DB_ROOT, Database
from locosql.generator import prompts
from locosql.generator.budget import Budget, BudgetExceeded, Price
from locosql.generator.config import load_config
from locosql.generator.grounding import candidate_filters, conditioned_filters, grounded_schema
from locosql.generator.pipeline import GenConfig, Generator
from locosql.generator.schemas import Conversation
from locosql.generator.skeleton import Dials
from locosql.generator.verifier import Verifier

pytestmark = pytest.mark.skipif(not (DEFAULT_DB_ROOT / "world_1").exists(), reason="CoSQL DBs not downloaded")
CONFIGS = Path(__file__).resolve().parents[1] / "locosql" / "generator" / "configs"


@pytest.fixture(scope="module")
def world():
    return Database("world_1")


# ---- grounding ----------------------------------------------------------------------
def test_grounded_schema_has_values_and_ranges(world):
    text = grounded_schema(world, ["city", "country"])
    assert "Continent" in text and "'Asia'" in text
    assert re.search(r"Population\s+INTEGER\s+range 42 \.\. 10500000", text)
    assert "JOIN city.CountryCode = country.Code" in text


def test_candidate_filters_are_executed_and_selective(world):
    cands = candidate_filters(world, "country")
    assert cands
    n = world.tables["country"].row_count
    for c in cands:
        rows = world.execute(f'SELECT COUNT(*) FROM "country" WHERE {c.sql}').rows[0][0]
        assert rows == c.rows and 0 < rows < n


def test_conditioned_filters_respect_current_state(world):
    base = ("SELECT T1.Name FROM city AS T1 JOIN country AS T2 ON T1.CountryCode = T2.Code "
            "WHERE T2.Continent = 'Asia'")
    got = conditioned_filters(world, base, candidate_filters(world, "city") + candidate_filters(world, "country"))
    assert got and all("Continent" not in c.display for c in got)  # constrained column is skipped
    assert all("England" not in c.display for c in got)            # no English district in Asia


# ---- verifier -----------------------------------------------------------------------
def _hist(v, idx, sql, thread=0):
    out, _ = v.run(sql)
    return {"turn_index": idx, "thread": thread, "sql_query": sql, "output": out}


@pytest.mark.parametrize("sql,code", [
    ("Here is the SQL you asked for", "parse_error"),
    ("SELECT nope FROM country", "exec_error"),
    ("SELECT Name FROM country WHERE Continent = 'Atlantis'", "empty_result"),
    ("SELECT Name FROM city", "foreign_table"),
])
def test_verifier_rejects(world, sql, code):
    v = Verifier(world)
    verdict = v.verify(turn_type="new_thread", thread=0, thread_tables=["country"], user_query="x", sql=sql,
                       history=[])
    assert not verdict.ok and verdict.code == code


def test_verifier_noop_edit(world):
    v = Verifier(world)
    h = [_hist(v, 0, "SELECT Name FROM country WHERE Continent = 'Asia'")]
    verdict = v.verify(turn_type="refine", thread=0, thread_tables=["country"], user_query="x", history=h,
                       sql="SELECT Name FROM country WHERE Continent = 'Asia' AND Population >= 0")
    assert verdict.code == "noop_edit"


def test_verifier_result_reference(world):
    v = Verifier(world)
    h = [_hist(v, 0, "SELECT Name, Population FROM country WHERE Continent = 'Asia' ORDER BY Population DESC")]
    second = h[0]["output"].rows[1][0]  # 'India'
    kw = dict(turn_type="refine", thread=0, thread_tables=["country", "city"], history=h, ref_turn=0)
    sql = f"SELECT T1.Name FROM city AS T1 JOIN country AS T2 ON T1.CountryCode = T2.Code WHERE T2.Name = '{second}'"
    ok = v.verify(user_query="which cities does the second one have?", sql=sql, **kw)
    assert ok.ok and ok.result_ref == {"value": second, "origin_turn": 0, "row": 1, "column": "Name"}
    assert v.verify(user_query=f"cities in {second}?", sql=sql, **kw).code == "result_ref_leaked"
    assert v.verify(user_query="cities of the big one", sql="SELECT Name FROM city WHERE Population > 9000000",
                    **kw).code == "result_ref_missing"


# ---- prompts, config, budget --------------------------------------------------------
def test_templates_render_without_placeholders():
    assert "$" not in prompts.system()
    guide = prompts._static("guide")
    assert "$500" in guide and "$$" not in guide


def test_config_loads_with_overrides():
    cfg = load_config(CONFIGS / "pilot.yaml", ["n=3", "budget.max_usd=0.5", "dials.result_ref_rate=0.2"])
    assert cfg.n == 3 and cfg.budget.max_usd == 0.5 and cfg.dials.result_ref_rate == 0.2
    assert cfg.price().cost(1_000_000, 1_000_000) == pytest.approx(5.25)
    for p in CONFIGS.glob("*.yaml"):
        load_config(p)


def test_budget_stops():
    b = Budget(0.01, Price(1.0, 10.0))
    b.charge(0, 999)
    b.check()
    b.charge(0, 2)
    with pytest.raises(BudgetExceeded):
        b.check()
    with pytest.raises(ValueError):
        Budget(1.0, None)


# ---- scripted end-to-end ------------------------------------------------------------
PLAN = re.compile(r"^\[(\d+)\] (\w+)(?: \| thread (\d+) \(tables: (\w+))?(.*)$", re.M)


def _result_value(prompt: str, ref: int):
    """A (column, value) shown in turn ``ref``'s RESULT block that its SQL does not already contain."""
    hist = prompt.split("# Conversation so far")[1].split("# Filters that still")[0]
    block = hist.split(f"\n[{ref}] ", 1)[1].split("\n[")[0]
    sql = " ".join(re.findall(r"SQL: (.*)", hist))  # avoid any value already in the SQL state
    cols = re.search(r"RESULT \(\d+ rows?\): (.*)", block).group(1).split(" | ")
    for row in re.findall(r"^\s+\d+\. (.*)$", block, re.M)[1:] + re.findall(r"^\s+\d+\. (.*)$", block, re.M)[:1]:
        for col, val in zip(cols, row.split(" | ")):
            if val != "NULL" and not val.endswith("...") and f"'{val}'" not in sql and f" {val}" not in sql:
                return col, val
    raise AssertionError("no usable value")


class ScriptedLLM(L.LLM):
    """Writes trivially valid SQL for each planned turn; the first SQL turn is broken to exercise repair;
    result_ref turns filter on a value read from the RESULT block shown in the prompt."""
    provider = "scripted"

    def __init__(self):
        super().__init__("m", use_cache=False)
        self.bad_once = True

    def _sql(self, prompt: str, typ: str, table: str, rest: str) -> str:
        if typ == "chitchat":
            return ""
        m = re.search(r"RESULT of \[(\d+)\]", rest)
        if m:
            col, val = _result_value(prompt, int(m.group(1)))
            return f"SELECT * FROM {table} WHERE \"{col}\" = '{val}'" if not val.isdigit() else \
                f"SELECT * FROM {table} WHERE \"{col}\" = {val}"
        return f"SELECT * FROM {table}"

    def _call(self, messages, system, schema, temperature, max_tokens, **kw):
        prompt = messages[-1]["content"]
        if schema.__name__ == "TurnFix":
            m = PLAN.search(prompt.split("# Turn to fix")[1].split("Plan: ", 1)[1])
            sql = self._sql(prompt, m.group(2), m.group(4), m.group(5))
            return L.LLMResponse(text=json.dumps({"user_query": "fixed", "sql_query": sql,
                                                  "has_elliptical_ref": False, "required_context": []}))
        turns = []
        plan = prompt.split("# Write the next")[1].split("# Reply format")[0]
        for m in PLAN.finditer(plan):
            sql = self._sql(prompt, m.group(2), m.group(4), m.group(5))
            if sql and self.bad_once:
                sql, self.bad_once = "Based on the schema, here is SQL", False
            turns.append({"turn_index": int(m.group(1)), "user_query": f"the one we saw {m.group(1)}",
                          "sql_query": sql, "has_elliptical_ref": False, "required_context": []})
        return L.LLMResponse(text=json.dumps({"turns": turns}), input_tokens=1000, output_tokens=100)


def test_generate_end_to_end():
    budget = Budget(None, Price(1.0, 1.0))
    gen = Generator(ScriptedLLM(), GenConfig(chunk_size=8), budget=budget)
    conv = gen.generate("t0", "world_1", Dials(num_turns=30, result_ref_rate=0.5), seed=3)
    Conversation.model_validate(conv)
    turns = conv["turns"]
    assert [t["turn_index"] for t in turns] == list(range(30))
    assert conv["generator"]["repairs"] >= 1 and "parse_error" in turns[0]["repair_log"] + turns[1]["repair_log"]
    assert conv["generator"]["usage"]["calls"] > 0 and conv["generator"]["usage"]["cost_usd"] > 0
    sql_turns = [t for t in turns if not t["is_chitchat"]]
    assert all(t["result"]["num_rows"] > 0 and t["result"]["rows"] and t["result"]["columns"] for t in sql_turns)
    assert all(t["sql_query"] == "" and t["result"] is None for t in turns if t["is_chitchat"])
    assert any(t["turn_type"] == "return" and t["return_to_turn"] is not None for t in turns)
    refs = [t for t in turns if t["result_dependencies"]]
    assert refs, "expected at least one verified result reference"
    for t in refs:
        d = t["result_dependencies"][0]
        origin = turns[d["origin_turn"]]["result"]
        assert origin["rows"][d["row"]][origin["columns"].index(d["column"])] == d["value"]
        assert d["distance"] == t["turn_index"] - d["origin_turn"] >= 1
