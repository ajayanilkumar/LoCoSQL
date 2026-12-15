"""Offline tests of the generator: grounding, verifier, prompts, config, budget and a scripted end-to-end run."""

import json
import random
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
from locosql.generator.references import pick_target, salient_rows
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


def test_verifier_tool_output_reference(world):
    v = Verifier(world)
    h = [_hist(v, 0, "SELECT Name, LifeExpectancy FROM country WHERE Continent = 'Asia' ORDER BY Population DESC")]
    h[0]["user_query"], h[0]["literals"] = "asian countries by size", {"asia"}
    ref = pick_target(world, turn_index=20, thread=1, thread_tables=["city", "country"], history=h,
                      base_sql="SELECT T1.Name FROM city AS T1 JOIN country AS T2 ON T1.CountryCode = T2.Code",
                      rng=random.Random(0), distance_weights={"far": 1.0}, named_rate=0.0)
    assert ref is not None and ref.distance == 20 and ref.cross_thread and ref.style == "descriptive"
    assert ref.descriptor and "highest" in ref.descriptor or "lowest" in ref.descriptor or "only" in ref.descriptor
    sql = ("SELECT T1.Name FROM city AS T1 JOIN country AS T2 ON T1.CountryCode = T2.Code WHERE "
           + ref.filter_sql.replace('"T2"', "T2").replace('"Name"', "Name"))
    kw = dict(turn_type="refine", thread=1, thread_tables=["country", "city"], history=h, ref=ref)
    assert v.verify(user_query="cities of that long-lived one from before?", sql=sql, **kw).ok
    assert v.verify(user_query=f"cities in {ref.value}?", sql=sql, **kw).code == "tool_ref_leaked"
    assert v.verify(user_query="cities of that one", sql="SELECT T1.Name FROM city AS T1 JOIN country AS T2 ON "
                    "T1.CountryCode = T2.Code WHERE T1.Population > 9000000", **kw).code == "tool_ref_missing"


def test_salient_rows_are_properties_not_positions():
    rows = [["Dutch", 5.3], ["English", 9.5], ["Papiamento", 76.7], ["Spanish", 7.4]]
    got = {i: d for i, d, _ in salient_rows(["Language", "Percentage"], rows)}
    assert "highest Percentage" in got[2] and "lowest Percentage" in got[0]


# ---- prompts, config, budget --------------------------------------------------------
def test_templates_render_without_placeholders():
    assert "$" not in prompts.system()
    guide = prompts._static("guide")
    assert "$500" in guide and "$$" not in guide


def test_config_loads_with_overrides():
    cfg = load_config(CONFIGS / "gonogo_spider.yaml", ["n=3", "budget.max_usd=0.5", "dials.tool_ref_rate=0.2"])
    assert cfg.n == 3 and cfg.budget.max_usd == 0.5 and cfg.dials.tool_ref_rate == 0.2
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


class ScriptedLLM(L.LLM):
    """Writes trivially valid SQL for each planned turn; the first SQL turn is broken to exercise repair;
    tool_output_ref turns use the filter injected into their plan line."""
    provider = "scripted"

    def __init__(self):
        super().__init__("m", use_cache=False)
        self.bad_once = True

    def _sql(self, prompt: str, typ: str, table: str, rest: str) -> str:
        if typ == "chitchat":
            return ""
        base = f"SELECT * FROM {table}"
        k = re.search(r"restore turn (\d+)", rest)
        if k:  # a return reproduces the target turn's SQL
            hist = prompt.split("# Conversation so far")[1]
            found = re.search(rf"\n\[{k.group(1)}\] [^\n]*\n    SQL: ([^\n]*)", hist)
            base = found.group(1) if found else base  # target written in this same chunk
        m = re.search(r"filters on (\w+)\.(\w+) = (.+?) \| elliptical", rest)
        if m:  # the injected tool-output reference
            return f"{base} {'AND' if ' WHERE ' in base else 'WHERE'} {m.group(1)}.{m.group(2)} = {m.group(3)}"
        return base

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
    gen = Generator(ScriptedLLM(), GenConfig(chunk_size=8, dataset_rows=20), budget=budget)
    conv = gen.generate("t0", "world_1", Dials(num_turns=40, tool_ref_rate=0.4, return_tool_ref_rate=1.0), seed=3)
    Conversation.model_validate(conv)
    turns = conv["turns"]
    assert [t["turn_index"] for t in turns] == list(range(40))
    assert conv["generator"]["repairs"] >= 1 and "parse_error" in turns[0]["repair_log"] + turns[1]["repair_log"]
    assert conv["generator"]["usage"]["calls"] > 0 and conv["generator"]["usage"]["cost_usd"] > 0
    sql_turns = [t for t in turns if not t["is_chitchat"]]
    assert all(t["result"]["num_rows"] > 0 and 0 < len(t["result"]["rows"]) <= 20 for t in sql_turns)
    assert all(t["sql_query"] == "" and t["result"] is None for t in turns if t["is_chitchat"])
    assert any(t["turn_type"] == "return" and t["return_to_turn"] is not None for t in turns)
    # tool-output references: value comes from the referenced result and from no earlier SQL or utterance
    refs = [t for t in turns if t["references_tool_output"]]
    assert refs, "expected at least one verified tool-output reference"
    for t in refs:
        r = t["tool_output_references"][0]
        origin = turns[r["origin_turn"]]["result"]
        assert origin["rows"][r["row"]][origin["columns"].index(r["column"])] == r["value"]
        assert r["distance"] == t["turn_index"] - r["origin_turn"] >= 1
        earlier = " ".join(x["sql_query"] for x in turns[:t["turn_index"]])
        assert f"'{r['value']}'" not in earlier
    # context length grows monotonically and matches the stats
    ctx = [t["context_tokens"] for t in turns]
    assert ctx == sorted(ctx) and ctx[0] == 0 and conv["stats"]["total_tokens"] > ctx[-1]
    assert 0 < conv["stats"]["tool_output_tokens"] < conv["stats"]["total_tokens"]


# ---- catalog ------------------------------------------------------------------------
def test_catalog_similarity_and_clusters():
    from locosql.catalog import _tfidf, cluster

    v = _tfidf(["driver standings points wins", "constructor standings points wins", "circuit location country"])
    sim = v @ v.T
    assert sim[0, 1] > sim[0, 2]
    labels = cluster(v, threshold=0.95)
    assert labels[0] == labels[1] != labels[2]


def test_thread_similarity_dial_prefers_related_tables():
    from locosql.catalog import table_similarity
    from locosql.generator.skeleton import plan_session

    if not table_similarity("formula_1"):
        pytest.skip("no catalog or BIRD databases")
    db = Database("formula_1")
    sim = table_similarity("formula_1")

    def mean_sim(s):
        vals = []
        for seed in range(25):
            a = [t.tables[0] for t in plan_session(db, random.Random(seed), Dials(num_turns=40, thread_similarity=s)).threads]
            vals += [sim[(x, y)] for i, x in enumerate(a) for y in a[i + 1:]]
        return sum(vals) / len(vals)

    assert mean_sim(1.0) > mean_sim(0.0)
