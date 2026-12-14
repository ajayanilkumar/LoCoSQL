from pydantic import BaseModel

from locosql import llm as L


class Out(BaseModel):
    sql: str


class FakeLLM(L.LLM):
    provider = "fake"

    def __init__(self, replies, **kw):
        super().__init__("m", **kw)
        self.replies, self.calls = list(replies), 0

    def _call(self, messages, system, schema, temperature, max_tokens, **kwargs):
        self.calls += 1
        return L.LLMResponse(text=self.replies.pop(0), model=self.spec, input_tokens=10, output_tokens=5)


def test_extract_json_variants():
    assert L._extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert L._extract_json('Sure! {"a": [1, 2]} hope this helps') == {"a": [1, 2]}


def test_schema_validation_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CACHE_DIR", tmp_path)
    fake = FakeLLM(["not json", '{"sql": "SELECT 1"}'])
    r = fake.generate("q", schema=Out)
    assert r.parsed.sql == "SELECT 1" and fake.calls == 2


def test_cache_hit_skips_call(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CACHE_DIR", tmp_path)
    fake = FakeLLM(['{"sql": "SELECT 2"}'])
    fake.generate("q", schema=Out)
    r = fake.generate("q", schema=Out)
    assert r.cached and r.parsed.sql == "SELECT 2" and fake.calls == 1


def test_factory_specs():
    assert L.get_llm("openai:gpt-x").provider == "openai"
    assert L.get_llm("gpt-x").model == "gpt-x"
    assert L.get_llm("ollama:llama3").provider == "ollama"
    assert L._is_reasoning_model("gpt-5.2") and not L._is_reasoning_model("gpt-4.1")
