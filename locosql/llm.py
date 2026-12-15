"""Provider-agnostic LLM client used by the generator and the evaluation harness.

A model is named by a spec string ``"<provider>:<model>"``:

    openai:gpt-5.2                    OpenAI (OPENAI_API_KEY)
    anthropic:claude-sonnet-5-5       Anthropic (ANTHROPIC_API_KEY)
    gemini:gemini-3-pro-preview       Google Gemini (GOOGLE_API_KEY / GEMINI_API_KEY)
    openrouter:qwen/qwen3-32b         any OpenAI-compatible host with a preset base URL:
    together:..., groq:..., deepseek:..., fireworks:..., mistral:..., xai:...
    ollama:llama3.1                   local Ollama (http://localhost:11434/v1)
    vllm:Qwen/Qwen3-8B                local vLLM (VLLM_BASE_URL, default http://localhost:8000/v1)
    compat:<model>                    any other OpenAI-compatible server
                                      (LOCOSQL_COMPAT_BASE_URL / LOCOSQL_COMPAT_API_KEY)
    litellm:<litellm-model-string>    anything LiteLLM supports (pip install litellm)

Every call goes through :class:`LLM.generate`, which adds:
  * structured output: pass a pydantic model as ``schema`` and get a validated instance back
    (native structured output where the provider has it, JSON mode + validation + retry otherwise),
  * an on-disk response cache (``.cache/llm``) so evaluation reruns are free and reproducible,
  * retries with exponential backoff on rate limits / transient server errors,
  * token accounting per model (:data:`USAGE`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

CACHE_DIR = Path(os.getenv("LOCOSQL_CACHE_DIR", Path(__file__).resolve().parents[1] / ".cache" / "llm"))

OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str, str]] = {
    # provider: (base_url, api-key env var)
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", ""),
    "vllm": (os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"), "VLLM_API_KEY"),
    "compat": (os.getenv("LOCOSQL_COMPAT_BASE_URL", ""), "LOCOSQL_COMPAT_API_KEY"),
}

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
RETRY_NAMES = {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError",
               "ServiceUnavailableError", "OverloadedError", "ServerError", "Timeout"}


# --------------------------------------------------------------------------------------
# Usage accounting
# --------------------------------------------------------------------------------------
@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0     # of input_tokens, served from the provider's prompt cache (cheaper)


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_model: dict[str, Usage] = {}

    def add(self, model: str, inp: int, out: int, cached: bool, cached_inp: int = 0) -> None:
        with self._lock:
            u = self.by_model.setdefault(model, Usage())
            u.calls += 1
            u.cached_calls += int(cached)
            if not cached:
                u.input_tokens += inp
                u.output_tokens += out
                u.cached_input_tokens += cached_inp

    def summary(self) -> dict[str, dict[str, int]]:
        return {m: vars(u).copy() for m, u in self.by_model.items()}


USAGE = UsageTracker()


@dataclass
class LLMResponse:
    text: str
    parsed: Any = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0     # prompt-cache hits reported by the provider (billed at a discount)
    model: str = ""
    cached: bool = False             # served from our on-disk cache (not billed at all)
    raw: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return type(exc).__name__ in RETRY_NAMES or status in RETRY_STATUS


def _extract_json(text: str) -> Any:
    """Parse JSON from a model reply that may be wrapped in prose or ``` fences."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        end = max(text.rfind("}"), text.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def _schema_instruction(schema: type[BaseModel]) -> str:
    return ("Respond with a single JSON object (no prose, no code fences) that validates against this "
            f"JSON schema:\n{json.dumps(schema.model_json_schema())}")


def _openai_cached(r: Any) -> int:
    """Prompt tokens served from OpenAI's automatic prompt cache (usage.prompt_tokens_details.cached_tokens)."""
    details = getattr(getattr(r, "usage", None), "prompt_tokens_details", None)
    return int(getattr(details, "cached_tokens", 0) or 0)


def _is_reasoning_model(model: str) -> bool:
    m = model.lower().split("/")[-1]
    return bool(re.match(r"^(o\d|gpt-5|gpt-6)", m))


# --------------------------------------------------------------------------------------
# Base client
# --------------------------------------------------------------------------------------
class LLM(ABC):
    provider: str = ""

    def __init__(self, model: str, *, max_retries: int = 6, use_cache: bool = True, **default_kwargs: Any):
        self.model = model
        self.max_retries = max_retries
        self.use_cache = use_cache and os.getenv("LOCOSQL_NO_CACHE") != "1"
        self.default_kwargs = default_kwargs

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model}"

    # ---- provider hook ------------------------------------------------------------
    @abstractmethod
    def _call(self, messages: list[dict], system: str | None, schema: type[BaseModel] | None,
              temperature: float | None, max_tokens: int | None, **kwargs: Any) -> LLMResponse:
        """Make one API call. Return parsed object in ``.parsed`` if the provider parsed natively."""

    # ---- public API ---------------------------------------------------------------
    def generate(self, messages: list[dict] | str, *, system: str | None = None,
                 schema: type[BaseModel] | None = None, temperature: float | None = None,
                 max_tokens: int | None = None, cache_tag: str = "", **kwargs: Any) -> LLMResponse:
        """Generate a reply. ``messages`` is a list of {role, content} dicts or a single user string.

        ``cache_tag`` distinguishes otherwise-identical requests that should not share a cache entry
        (e.g. several samples at temperature > 0).
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        kwargs = {**self.default_kwargs, **kwargs}
        key = self._cache_key(messages, system, schema, temperature, max_tokens, cache_tag, kwargs)
        if self.use_cache and (hit := self._cache_get(key)) is not None:
            resp = LLMResponse(text=hit["text"], model=self.spec, cached=True,
                               input_tokens=hit.get("input_tokens", 0), output_tokens=hit.get("output_tokens", 0))
            if schema is not None:
                resp.parsed = schema.model_validate(_extract_json(resp.text))
            USAGE.add(self.spec, 0, 0, cached=True)
            return resp

        resp = self._generate_with_validation(messages, system, schema, temperature, max_tokens, kwargs)
        USAGE.add(self.spec, resp.input_tokens, resp.output_tokens, cached=False,
                  cached_inp=resp.cached_input_tokens)
        if self.use_cache:
            self._cache_put(key, {"text": resp.text, "input_tokens": resp.input_tokens,
                                  "output_tokens": resp.output_tokens, "model": self.spec})
        return resp

    def _generate_with_validation(self, messages, system, schema, temperature, max_tokens, kwargs) -> LLMResponse:
        attempts, last_err = 0, None
        msgs = list(messages)
        while attempts < 3:
            attempts += 1
            resp = self._with_retries(msgs, system, schema, temperature, max_tokens, kwargs)
            if schema is None:
                return resp
            if resp.parsed is not None:
                if not resp.text:
                    resp.text = resp.parsed.model_dump_json()
                return resp
            try:
                resp.parsed = schema.model_validate(_extract_json(resp.text))
                resp.text = resp.parsed.model_dump_json()
                return resp
            except (json.JSONDecodeError, ValidationError, ValueError) as e:  # ask the model to fix it
                last_err = e
                msgs = list(messages) + [
                    {"role": "assistant", "content": resp.text[:20000]},
                    {"role": "user", "content": f"Your reply was not valid JSON for the schema: {str(e)[:1500]}\n"
                                                "Reply again with only the corrected JSON object."},
                ]
        raise LLMError(f"{self.spec}: could not obtain schema-valid output: {last_err}")

    def _with_retries(self, messages, system, schema, temperature, max_tokens, kwargs) -> LLMResponse:
        for i in range(self.max_retries + 1):
            try:
                return self._call(messages, system, schema, temperature, max_tokens, **kwargs)
            except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                if i == self.max_retries or not _is_retryable(e):
                    raise
                time.sleep(min(60.0, 2 ** i + random.random()))
        raise AssertionError("unreachable")

    # ---- cache --------------------------------------------------------------------
    def _cache_key(self, messages, system, schema, temperature, max_tokens, tag, kwargs) -> str:
        blob = json.dumps({"spec": self.spec, "messages": messages, "system": system,
                           "schema": schema.model_json_schema() if schema else None,
                           "temperature": temperature, "max_tokens": max_tokens, "tag": tag,
                           "kwargs": kwargs}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        p = CACHE_DIR / key[:2] / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        p = CACHE_DIR / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(p)


# --------------------------------------------------------------------------------------
# OpenAI and OpenAI-compatible
# --------------------------------------------------------------------------------------
class OpenAILLM(LLM):
    provider = "openai"

    def __init__(self, model: str, *, base_url: str | None = None, api_key: str | None = None,
                 provider_name: str = "openai", native_structured: bool | None = None, **kw: Any):
        super().__init__(model, **kw)
        from openai import OpenAI

        self.provider = provider_name
        self.client = OpenAI(base_url=base_url or None, api_key=api_key or os.getenv("OPENAI_API_KEY") or "none",
                             timeout=float(os.getenv("LOCOSQL_TIMEOUT", "600")), max_retries=0)
        # Native json_schema parsing is reliable on api.openai.com; other hosts get JSON mode.
        self.native_structured = (provider_name == "openai") if native_structured is None else native_structured
        self._json_mode_ok = True

    def _params(self, temperature, max_tokens, kwargs) -> dict:
        p: dict[str, Any] = dict(kwargs)
        reasoning = _is_reasoning_model(self.model)
        if temperature is not None and not reasoning:
            p["temperature"] = temperature
        if max_tokens is not None:
            p["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = max_tokens
        return p

    def _call(self, messages, system, schema, temperature, max_tokens, **kwargs) -> LLMResponse:
        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        params = self._params(temperature, max_tokens, kwargs)
        if schema is not None and self.native_structured:
            try:
                r = self.client.chat.completions.parse(model=self.model, messages=msgs, response_format=schema,
                                                       **params)
                msg = r.choices[0].message
                return LLMResponse(text=msg.content or "", parsed=msg.parsed, model=self.spec,
                                   input_tokens=r.usage.prompt_tokens if r.usage else 0,
                                   output_tokens=r.usage.completion_tokens if r.usage else 0,
                                   cached_input_tokens=_openai_cached(r))
            except Exception as e:  # noqa: BLE001 - schema not strict-compatible etc. -> JSON mode
                if _is_retryable(e):
                    raise
                self.native_structured = False
        if schema is not None:
            msgs = msgs[:-1] + [{"role": msgs[-1]["role"],
                                 "content": f"{msgs[-1]['content']}\n\n{_schema_instruction(schema)}"}]
            if self._json_mode_ok:
                params["response_format"] = {"type": "json_object"}
        try:
            r = self.client.chat.completions.create(model=self.model, messages=msgs, **params)
        except Exception as e:  # noqa: BLE001 - some servers reject response_format
            if "response_format" in params and not _is_retryable(e):
                self._json_mode_ok = False
                params.pop("response_format")
                r = self.client.chat.completions.create(model=self.model, messages=msgs, **params)
            else:
                raise
        return LLMResponse(text=r.choices[0].message.content or "", model=self.spec,
                           input_tokens=r.usage.prompt_tokens if r.usage else 0,
                           output_tokens=r.usage.completion_tokens if r.usage else 0,
                           cached_input_tokens=_openai_cached(r))


# --------------------------------------------------------------------------------------
# Anthropic
# --------------------------------------------------------------------------------------
class AnthropicLLM(LLM):
    provider = "anthropic"

    def __init__(self, model: str, **kw: Any):
        super().__init__(model, **kw)
        import anthropic

        self.client = anthropic.Anthropic(max_retries=0, timeout=float(os.getenv("LOCOSQL_TIMEOUT", "600")))

    def _call(self, messages, system, schema, temperature, max_tokens, **kwargs) -> LLMResponse:
        params: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens or 16000,
                                  **kwargs}
        if system:
            params["system"] = system
        if temperature is not None:
            params["temperature"] = temperature
        if schema is not None:  # forced tool call = reliable structured output
            params["tools"] = [{"name": "respond", "description": "Return the answer.",
                                "input_schema": schema.model_json_schema()}]
            params["tool_choice"] = {"type": "tool", "name": "respond"}
        r = self.client.messages.create(**params)
        usage = (r.usage.input_tokens, r.usage.output_tokens)
        if schema is not None:
            block = next((b for b in r.content if b.type == "tool_use"), None)
            if block is not None:
                parsed = schema.model_validate(block.input)
                return LLMResponse(text=parsed.model_dump_json(), parsed=parsed, model=self.spec,
                                   input_tokens=usage[0], output_tokens=usage[1])
        text = "".join(b.text for b in r.content if b.type == "text")
        return LLMResponse(text=text, model=self.spec, input_tokens=usage[0], output_tokens=usage[1])


# --------------------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------------------
class GeminiLLM(LLM):
    provider = "gemini"

    def __init__(self, model: str, **kw: Any):
        super().__init__(model, **kw)
        from google import genai

        self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))

    def _call(self, messages, system, schema, temperature, max_tokens, **kwargs) -> LLMResponse:
        from google.genai import types

        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in messages]
        cfg: dict[str, Any] = dict(kwargs)
        if system:
            cfg["system_instruction"] = system
        if temperature is not None:
            cfg["temperature"] = temperature
        if max_tokens is not None:
            cfg["max_output_tokens"] = max_tokens
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema
        r = self.client.models.generate_content(model=self.model, contents=contents,
                                                config=types.GenerateContentConfig(**cfg))
        um = r.usage_metadata
        return LLMResponse(text=r.text or "", parsed=getattr(r, "parsed", None) if schema else None,
                           model=self.spec, input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                           output_tokens=getattr(um, "candidates_token_count", 0) or 0)


# --------------------------------------------------------------------------------------
# LiteLLM (catch-all)
# --------------------------------------------------------------------------------------
class LiteLLM(LLM):
    provider = "litellm"

    def _call(self, messages, system, schema, temperature, max_tokens, **kwargs) -> LLMResponse:
        import litellm

        msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        if schema is not None:
            msgs[-1] = {"role": msgs[-1]["role"], "content": f"{msgs[-1]['content']}\n\n{_schema_instruction(schema)}"}
        params = dict(kwargs)
        if temperature is not None:
            params["temperature"] = temperature
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        r = litellm.completion(model=self.model, messages=msgs, **params)
        u = getattr(r, "usage", None)
        return LLMResponse(text=r.choices[0].message.content or "", model=self.spec,
                           input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                           output_tokens=getattr(u, "completion_tokens", 0) or 0)


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------
def get_llm(spec: str, **kwargs: Any) -> LLM:
    """Build a client from ``"provider:model"`` (a bare model name defaults to OpenAI)."""
    provider, _, model = spec.partition(":")
    if not model:
        provider, model = "openai", spec
    provider = provider.lower()
    if provider == "openai":
        return OpenAILLM(model, base_url=os.getenv("OPENAI_BASE_URL"), **kwargs)
    if provider in OPENAI_COMPATIBLE_PRESETS:
        base_url, key_env = OPENAI_COMPATIBLE_PRESETS[provider]
        base_url = kwargs.pop("base_url", None) or base_url
        if not base_url:
            raise LLMError(f"{provider}: no base URL (set LOCOSQL_COMPAT_BASE_URL or pass base_url)")
        return OpenAILLM(model, base_url=base_url, api_key=os.getenv(key_env, "") if key_env else "none",
                         provider_name=provider, **kwargs)
    if provider == "anthropic":
        return AnthropicLLM(model, **kwargs)
    if provider in ("gemini", "google"):
        return GeminiLLM(model, **kwargs)
    if provider == "litellm":
        return LiteLLM(model, **kwargs)
    raise LLMError(f"Unknown provider '{provider}' in spec '{spec}'")
