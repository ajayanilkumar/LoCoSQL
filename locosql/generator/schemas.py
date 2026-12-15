"""Every field the generator reads from the LLM API and every field it writes, in one place.

1. **API structured output** (``TurnDraft``, ``ChunkDraft``, ``TurnFix``). These pydantic models are sent
   as the response schema of each call (native structured output on OpenAI, a forced tool call on
   Anthropic, JSON schema + validation elsewhere). Field names and descriptions below are exactly what
   the model sees, and every reply is validated against them before use.
2. **Dataset record** (``Conversation`` > ``Turn`` > ...). One ``Conversation`` per JSONL line. The
   generator builds these models, so a record that does not match the schema is never written.

``python -m locosql.generator.cli schema`` writes both as JSON Schema to ``locosql/generator/schema/``.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TurnType = Literal["new_thread", "refine", "override", "drop", "return", "chitchat"]


# ======================================================================================
# 1. What the LLM must return
# ======================================================================================
class TurnDraft(BaseModel):
    """One planned turn, written by the LLM."""
    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(description="Index of the planned turn this entry realizes (copy it from the plan).")
    user_query: str = Field(description="The analyst's utterance: natural business language, 4-25 words, no "
                                        "table/column identifiers or SQL words.")
    sql_query: str = Field(description="Complete, self-contained SQLite query for the conversation state after "
                                       "this turn, including inherited constraints. Empty string for chitchat.")
    has_elliptical_ref: bool = Field(description="True if the utterance can only be understood from earlier "
                                                 "turns (pronouns, ellipsis, unstated inherited values).")
    required_context: list[str] = Field(description="SQL fragments from EARLIER turns' SQL that this SQL needs and "
                                                    "the utterance does not restate. Empty for new_thread and "
                                                    "chitchat.")


class ChunkDraft(BaseModel):
    """Reply to a chunk prompt: the next planned turns, in order."""
    model_config = ConfigDict(extra="forbid")

    turns: list[TurnDraft] = Field(description="Exactly one entry per planned turn of this chunk, in order.")


class TurnFix(BaseModel):
    """Reply to a repair prompt: a corrected version of one turn that failed validation."""
    model_config = ConfigDict(extra="forbid")

    user_query: str = Field(description=TurnDraft.model_fields["user_query"].description)
    sql_query: str = Field(description=TurnDraft.model_fields["sql_query"].description)
    has_elliptical_ref: bool = Field(description=TurnDraft.model_fields["has_elliptical_ref"].description)
    required_context: list[str] = Field(description=TurnDraft.model_fields["required_context"].description)


def field_list(model: type[BaseModel]) -> str:
    """``name (type): description`` lines, used to state the reply format inside prompts."""
    out = []
    for name, f in model.model_fields.items():
        t = getattr(f.annotation, "__name__", str(f.annotation)).replace("typing.", "")
        out.append(f"- {name} ({t}): {f.description}")
    return "\n".join(out)


# ======================================================================================
# 2. What the generator writes (one Conversation per JSONL line)
# ======================================================================================
class GroundTruthAtoms(BaseModel):
    entities: list[str] = Field(description="Atoms NEW at this turn that name tables, projections, grouping or "
                                            "ordering (table:, select:, group:, order:).")
    logic: list[str] = Field(description="Atoms NEW at this turn that constrain rows (where:, having:, join:, "
                                         "limit:, distinct, setop:).")


class ContextDependency(BaseModel):
    atom: str = Field(description="Canonical SQL atom this turn's gold SQL needs but its utterance does not state, "
                                  "e.g. \"where:country.continent = 'asia'\".")
    origin_turn: int = Field(description="Turn where the atom was introduced (last restated) in this thread.")
    distance: int = Field(description="turn_index - origin_turn: how far back the needed context is.")


class ResultInfo(BaseModel):
    """The tool output of the gold query: what the analyst saw before the next turn."""
    num_rows: int = Field(description="Rows returned by the gold SQL (always > 0 for v1 SQL turns).")
    columns: list[str] = Field(description="Result column names, as SQLite reports them.")
    rows: list[list] = Field(description="First rows of the result as the analyst saw them (up to the run's "
                                         "dataset_rows); the rest is reported as '... (n more rows)'.")
    hash: str = Field(description="Order-insensitive hash of all result rows, for quick execution matching.")


class ToolOutputReference(BaseModel):
    """A turn that asks about something the analyst saw in an earlier tool output."""
    origin_turn: int = Field(description="Turn whose result (tool output) contains the referenced row.")
    distance: int = Field(description="turn_index - origin_turn: how far back the referenced output is.")
    row: int = Field(description="0-based row of the referenced item in that result.")
    column: str = Field(description="Result column holding the identifying value.")
    value: str | int | float = Field(description="The identifying value. It occurs in no earlier SQL or utterance: "
                                                 "it is known only from the tool output.")
    descriptor: str = Field(description="What made the row memorable (highest/lowest measure, outlier, the only "
                                        "one with some category), as given to the writer.")
    style: Literal["descriptive", "named"] = Field(description="descriptive: the utterance describes the item "
                                                               "without naming it; named: it names the item.")
    filter_table: str = Field(description="Table of the current thread filtered on the value.")
    filter_column: str = Field(description="Column filtered on the value.")
    filter_display: str = Field(description="The filter, e.g. countrylanguage.Language = 'Papiamento'.")
    cross_thread: bool = Field(description="The output came from a different topic thread.")


class Turn(BaseModel):
    turn_index: int = Field(description="0-based position in the conversation.")
    turn_type: TurnType = Field(description="Planned discourse move: new_thread, refine, override (change an "
                                            "existing constraint), drop (remove one), return (restore an earlier "
                                            "thread state) or chitchat (no data request).")
    thread_id: Optional[int] = Field(description="Topic thread (index into plan.threads); null for chitchat.")
    return_to_turn: Optional[int] = Field(description="For return turns: the earlier turn whose state is restored.")
    user_query: str = Field(description="The analyst's utterance.")
    sql_query: str = Field(description="Gold SQLite query (complete, self-contained); empty for chitchat.")
    is_chitchat: bool = Field(description="True if the turn requests no data.")
    has_elliptical_ref: bool = Field(description="LLM's label: the utterance relies on earlier turns.")
    planned_elliptical: bool = Field(description="Planner's instruction: this turn was asked to be elliptical.")
    planned_op: Optional[str] = Field(description="Planner's hint for the kind of edit (filter, aggregate, join, ...).")
    ground_truth_atoms: GroundTruthAtoms = Field(description="Atoms introduced at this turn (not inherited).")
    required_context: list[str] = Field(description="LLM-listed SQL fragments from earlier turns, kept only if they "
                                                    "really occur in earlier gold SQL.")
    state_atoms: list[str] = Field(description="All canonical atoms of the gold SQL (the dialogue state).")
    context_dependencies: list[ContextDependency] = Field(
        description="Deterministic: inherited atoms the utterance does not restate, with origin and distance.")
    is_topic_switch: bool = Field(description="Deterministic: the thread differs from the previous SQL turn's.")
    is_return: bool = Field(description="Deterministic: re-enters a thread left earlier.")
    references_tool_output: bool = Field(False, description="The turn asks about something seen in an earlier "
                                                            "tool output (verified).")
    tool_output_references: list[ToolOutputReference] = Field(
        default_factory=list, description="What was referenced, where it came from and how far back.")
    context_tokens: int = Field(0, description="Tokens of the conversation before this turn, rendered with tool "
                                               "outputs (locosql.render, o200k tokenizer).")
    result: Optional[ResultInfo] = Field(description="Gold tool output (preview); null for chitchat.")
    repairs: int = Field(description="Repair rounds this turn needed during generation.")
    repair_log: list[str] = Field(default_factory=list, description="Verifier codes that triggered each repair "
                                                                    "(empty_result, noop_edit, ...).")
    flags: list[str] = Field(description="Quality warnings, e.g. planned_elliptical_without_required_context.")


class Usage(BaseModel):
    calls: int = Field(0, description="API calls made for this conversation (cache hits excluded).")
    input_tokens: int = Field(0, description="Prompt tokens billed for this conversation.")
    output_tokens: int = Field(0, description="Completion tokens (incl. reasoning) billed for this conversation.")
    cached_input_tokens: int = Field(0, description="Of input_tokens, served from the provider's prompt cache.")
    cost_usd: Optional[float] = Field(None, description="input/output tokens x the configured price; null if "
                                                        "the model has no price in the config.")


class GeneratorInfo(BaseModel):
    model: str = Field(description="provider:model spec that wrote the utterances and SQL.")
    seed: int = Field(description="Seed of the session planner (with db_id and dials it reproduces the plan).")
    repairs: int = Field(description="Total turn repairs in this conversation.")
    chunk_retries: int = Field(description="Chunks regenerated from scratch.")
    usage: Usage = Field(default_factory=Usage)


class ThreadInfo(BaseModel):
    tables: list[str] = Field(description="Tables of the thread; primary first, optional FK partner second.")
    join_on: Optional[str] = Field(description="Join condition between the two tables, if any.")


class PlanInfo(BaseModel):
    dials: dict = Field(description="Difficulty settings used by the planner (num_turns, rates, ...).")
    threads: list[ThreadInfo]


class ConversationStats(BaseModel):
    total_tokens: int = Field(description="Tokens of the whole conversation rendered with tool outputs.")
    tool_output_tokens: int = Field(description="Of which tool outputs (RESULT blocks).")
    num_tool_output_references: int
    max_reference_distance: int
    max_dependency_distance: int = Field(description="Largest context_dependencies distance.")


class Conversation(BaseModel):
    conversation_id: str = Field(description="Unique id, e.g. LoCoSQL_0042.")
    version: str = Field(description="Dataset format version.")
    db_id: str = Field(description="Database the conversation queries.")
    db_source: str = Field("spider_cosql", description="spider_cosql (Spider/CoSQL databases) or bird (BIRD dev).")
    db_domain: str = Field("", description="Business domain from the database catalog (data/catalog).")
    db_cluster: Optional[int] = Field(None, description="Catalog cluster of related databases.")
    split: Optional[str] = Field(None, description="dev or test; assigned per database so splits share no DB.")
    generator: GeneratorInfo
    plan: PlanInfo
    stats: ConversationStats
    turns: list[Turn]
