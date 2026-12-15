"""Run configuration: one YAML file is the whole input of a generation run.

See ``configs/*.yaml`` for annotated examples. Any key can be overridden on the command line with
``--set key=value`` (dotted keys for nested sections, e.g. ``--set budget.max_usd=2 dials.chitchat_rate=0.15``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .budget import Price, price_for
from .pipeline import GenConfig
from .skeleton import Dials


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BudgetConfig(_Strict):
    max_usd: Optional[float] = Field(None, description="Stop before spending more than this (needs a price).")
    price_per_mtok: Optional[dict[str, float]] = Field(
        None, description="{input: USD, output: USD} per 1M tokens; defaults to budget.PRICES for known models.")


class DialsConfig(_Strict):
    """Session difficulty (see skeleton.Dials); num_turns comes from ``lengths``."""
    chitchat_rate: float = 0.1
    ellipsis_rate: float = 0.55
    override_rate: float = 0.12
    drop_rate: float = 0.06
    join_rate: float = 0.5
    tool_ref_rate: float = 0.12          # refine turns asking about something seen in an earlier result
    return_tool_ref_rate: float = 0.3    # return turns that do so
    list_rate: float = 0.12              # refine turns that list individual records (large tool outputs)
    min_return_distance: int = 8
    thread_similarity: float = 0.7       # interleaved threads drawn toward related tables (data/catalog)

    def for_length(self, num_turns: int) -> Dials:
        return Dials(num_turns=num_turns, **self.model_dump())


class GenerationConfig(_Strict):
    """Prompting and verification knobs (see pipeline.GenConfig)."""
    chunk_size: int = 10
    max_repairs: int = 2
    max_chunk_retries: int = 2
    values_per_column: int = 6
    filters_per_table: int = 14
    conditioned_filters: int = 8
    preview_rows: int = 5
    full_results: int = 12
    dataset_rows: int = 50
    ref_distance_weights: dict[str, float] = Field(default_factory=lambda: {"near": 0.25, "mid": 0.35, "far": 0.4})
    ref_named_rate: float = 0.35
    ref_cross_thread: bool = True
    temperature: Optional[float] = 0.8
    max_tokens: Optional[int] = None

    def to_gen_config(self, llm_kwargs: dict) -> GenConfig:
        return GenConfig(**self.model_dump(), llm_kwargs=dict(llm_kwargs))


class RunConfig(_Strict):
    model: str = Field("openai:gpt-5.4-mini", description="provider:model, see locosql/llm.py")
    base_url: Optional[str] = None
    llm_kwargs: dict[str, Any] = Field(default_factory=dict, description="Passed to every API call.")
    output: Path = Path("data/locosql/v1/locosql_v1.jsonl")
    n: int = 10
    lengths: list[int] = Field(default_factory=lambda: [20, 30, 40, 50])
    balanced: bool = True
    seed: int = 13
    id_prefix: str = ""
    dev_fraction: float = 0.25
    workers: int = 4
    db_root: Optional[Path] = None
    dbs: Optional[list[str]] = None
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    dials: DialsConfig = Field(default_factory=DialsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    def price(self) -> Price | None:
        return price_for(self.model, self.budget.price_per_mtok)


def _set(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: Path | str | None, overrides: list[str] | None = None) -> RunConfig:
    data: dict = yaml.safe_load(Path(path).read_text()) if path else {}
    data = data or {}
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        _set(data, key.strip(), yaml.safe_load(raw))
    return RunConfig.model_validate(data)
