# LoCoSQL generator

Turns a run config (YAML) into LoCoSQL conversations (JSONL), one validated `Conversation` per line.
Only `run` calls an LLM API. Every other command works offline against the SQLite databases.

```bash
C=locosql/generator/configs/gonogo_spider.yaml
python -m locosql.generator.cli plan     --config $C              # session plans
python -m locosql.generator.cli preview  --config $C --save p.md  # the exact first prompt + response schema
python -m locosql.generator.cli estimate --config $C              # tokens and USD before spending anything
python -m locosql.generator.cli run      --config $C              # generate (paid; stops at budget.max_usd)
python -m locosql.generator.cli verify   data/locosql/v1/gonogo_spider.jsonl --show   # re-execute gold, token stats
python -m locosql.generator.cli schema                            # write schema/*.schema.json
```

Override any config key without editing the file: `--set n=4 budget.max_usd=0.5 model=openai:gpt-5.5`.
Runs are resumable (finished ids are skipped), failures go to `*.failures.jsonl`, and real token use and
cost are appended to `*.meta.json`. Responses are cached in `.cache/llm`, so a rerun is free.

## Folder

| File | Role |
|---|---|
| `configs/*.yaml` | **Input.** Model, size, databases, budget, difficulty dials, prompting knobs |
| `schemas.py` | **Every field name.** API structured output (`TurnDraft`, `ChunkDraft`, `TurnFix`) and the dataset record (`Conversation` > `Turn` > ...) |
| `schema/*.schema.json` | The same models exported as JSON Schema |
| `templates/*.md` | Prompt text: `system`, `guide`, `example`, `chunk`, `repair` (`$name` placeholders) |
| `skeleton.py` | Plans each session in code: threads (related tables, via the catalog), returns, chitchat, overrides, drops, elliptical turns, record listings, tool-output references |
| `grounding.py` | Injections: column profiles with values/ranges, executed WHERE clauses with row counts, filters re-verified on each thread's current query |
| `references.py` | Chooses what a tool-output reference is about, from real earlier results (dynamic injection) |
| `verifier.py` | Runs every gold query; rejects empty results, wrong tables, unrestored returns, no-op edits and broken references |
| `pipeline.py` | plan -> ground -> write -> verify -> repair -> annotate |
| `budget.py` | USD prices (incl. cached input) and the spending cap |
| `config.py`, `cli.py` | YAML loading and the commands above |
| `../catalog.py` | One-time database catalog: descriptions, personas, embeddings, clusters, table similarity |

## Pipeline

1. **Plan.** `skeleton.plan_session` fixes every turn's type, thread, elliptical flag, edit hint (`op`) and
   return target in code, so turn-type labels are exact. With `thread_similarity`, interleaved threads use
   related tables (catalog similarity). That is realistic for one analyst, and harder for memory, because
   similar threads invite filters carried into the wrong thread.
2. **Ground.** For the session's tables, the prompt gets:
   - the business setting (domain, description, analyst persona, table descriptions) from the catalog;
   - a profile of every column (type, key role, distinct count, example values or observed range);
   - candidate WHERE clauses that have been executed, with their row counts;
   - before each chunk, the filters that still return rows on each thread's current query.
3. **Write.** The LLM realizes up to `chunk_size` planned turns per call. It sees the conversation so far
   with each query's result (the last `full_results` turns with `preview_rows` rows; older ones show a header
   only). A chunk ends before every tool-output reference, so its target is chosen from results that exist.
4. **Verify and repair.** `Verifier.verify` executes each gold query. A failing turn goes back to the model
   with the verifier's code and message, what the query returned, and the filters that still return rows
   (`TurnFix`, up to `max_repairs`). A chunk that cannot be fixed is regenerated (`max_chunk_retries`).
5. **Annotate.**
   - `locosql.state.analyze`: state atoms, context dependencies (origin turn, distance), topic switches, returns;
   - the reference targets: tool-output references;
   - `locosql.render`: per-turn context length in tokens, with tool outputs.

   The record is built as `schemas.Conversation`, so it always matches the schema.

### Tool outputs and references to them

Every SQL turn stores its tool output: up to `dataset_rows` rows (default 50), the row count and a hash.
Long contexts therefore cost nothing to generate. The rows come from executing the gold SQL, and the
generator itself only sees short previews.

A planned `tool_output_ref` turn asks about **something the analyst saw in an earlier result**.
`references.pick_target` decides what, at generation time:

- **Source result.** Near (1-4 turns back), mid (5-14) or far (15+), sampled by `ref_distance_weights`. It
  can come from another topic thread, when its values exist in the current thread's tables.
- **Memorable row.** The highest or lowest value of a measure, a clear outlier, or the only row with some
  category. Identifier columns never count, and a row is never chosen by position.
- **Identifying value.** E.g. a name or a code. It must appear in no earlier SQL or utterance (so it is
  known only from the tool output), exist in the current thread's tables, and narrow the current query
  without emptying it.

The target is injected into the plan line. The writer phrases it in one of two styles:

- **descriptive**: "the country with the crazy high life expectancy we saw earlier: what are its cities?".
  The value must not be named. Codes are always descriptive.
- **named**: "Papiamento came up in that language list: which countries speak it?".

The verifier checks that the SQL filters on the value and that a descriptive utterance doesn't leak it.
Each reference is recorded in `tool_output_references`. With 50-turn plans and a scripted writer, every one
of the 31 eligible Spider/CoSQL databases produces about 3.8 references per conversation, at median
distance 8 and up to 47 turns back.

## Fields

### API structured output (what the model must return)

`ChunkDraft = {turns: [TurnDraft]}`. `TurnFix` has the same fields as `TurnDraft` without `turn_index`.

| Field | Type | Meaning |
|---|---|---|
| `turn_index` | int | Planned turn this entry realizes |
| `user_query` | str | Analyst utterance in business language (no identifiers or SQL words) |
| `sql_query` | str | Complete, self-contained SQLite for the state after this turn; `""` for chitchat |
| `has_elliptical_ref` | bool | The utterance needs earlier turns to be understood |
| `required_context` | list[str] | Earlier SQL fragments this SQL needs and the utterance does not restate |

### Dataset record (one `Conversation` per JSONL line)

| Field | Meaning |
|---|---|
| `conversation_id`, `version`, `split` | Identity; the split is assigned per database |
| `db_id`, `db_source`, `db_domain`, `db_cluster` | Database, its source (`spider_cosql` or `bird`), and its catalog domain and cluster |
| `generator` | `model`, `seed`, `repairs`, `chunk_retries`, `usage {calls, input_tokens, output_tokens, cached_input_tokens, cost_usd}` |
| `plan` | `dials` and `threads [{tables, join_on}]` |
| `stats` | `total_tokens`, `tool_output_tokens`, `num_tool_output_references`, `max_reference_distance`, `max_dependency_distance` |
| `turns[]` | See below |

| Turn field | Source | Meaning |
|---|---|---|
| `turn_index`, `turn_type`, `thread_id`, `return_to_turn` | plan | Position, discourse move (`new_thread`, `refine`, `override`, `drop`, `return`, `chitchat`), topic thread, restored turn |
| `planned_elliptical`, `planned_op` | plan | What the planner asked for (`op`: filter, aggregate, list, join, tool_output_ref, ...) |
| `user_query`, `sql_query`, `has_elliptical_ref`, `required_context` | LLM | Utterance, gold SQL, LLM labels (`required_context` keeps only fragments found in earlier gold SQL) |
| `is_chitchat` | plan | No data request |
| `result {num_rows, columns, rows, hash}` | verifier | Tool output of the gold query (up to `dataset_rows` rows + hash of all rows) |
| `references_tool_output`, `tool_output_references [{origin_turn, distance, row, column, value, descriptor, style, filter_table, filter_column, filter_display, cross_thread}]` | references + verifier | The turn asks about something seen in an earlier tool output |
| `context_tokens` | render | Tokens of the conversation before this turn, with tool outputs |
| `state_atoms`, `ground_truth_atoms {entities, logic}` | state.py | Canonical SQL atoms: the whole state, and the part new at this turn |
| `context_dependencies [{atom, origin_turn, distance}]` | state.py | Inherited atoms the utterance does not restate, and how far back they come from |
| `is_topic_switch`, `is_return` | state.py | Thread changes |
| `repairs`, `repair_log`, `flags` | pipeline | Repair count, verifier codes that caused them, quality warnings |

## Database catalog (one-time)

```bash
python -m locosql.catalog build                        # offline TF-IDF similarity + clusters (done; committed)
python -m locosql.catalog describe --model openai:gpt-5.4-mini --yes   # LLM descriptions + personas, ~$0.46
python -m locosql.catalog embed --model openai:text-embedding-3-small  # re-cluster on the descriptions (<$0.01)
python -m locosql.catalog show [--db formula_1]
```

`data/catalog/catalog.json` covers all 176 databases (166 Spider/CoSQL, 10 BIRD dev). Without descriptions,
similarity comes from table and column names. With them, prompts also get the business setting.

## Cost

`estimate` uses the token constants from the December 2026 test runs and ignores prompt caching, so it is
conservative. Real cost depends on reasoning effort and repair rates; read the run's `*.meta.json` for
the measured figure. Prices in `budget.py` and the configs are from 2026-12-15.

| Config | Purpose | Model | Conversations | Estimate | Cap |
|---|---|---|---|---|---|
| `gonogo_spider.yaml` | go/no-go | gpt-5.4-mini, low | 6 (30/50 turns) | ~$0.70 | $1.00 |
| `gonogo_bird_long.yaml` | go/no-go, long context | gpt-5.4-mini, low | 4 (60/80 turns, BIRD) | ~$1.00 | $1.50 |
| `reference_gpt55.yaml` | go/no-go, generator choice | gpt-5.5, low | 2 (30 turns) | ~$1.10 | $1.20 |
| `final_spider.yaml` | release | winner of go/no-go | 300 (20-50) | ~$30 (mini) | $35 |
| `final_bird_long.yaml` | release, long context | winner of go/no-go | 90 (60-100, BIRD) | ~$28 (mini) | $35 |
| `local_ollama.yaml` | free local runs | any local model | 2 | free | none |

Any provider works: set `model` to `anthropic:...`, `gemini:...`, `openrouter:...`, `together:...`,
`ollama:...`, `vllm:...` or `compat:<model>` with `base_url` (see `locosql/llm.py`). For a model without a
built-in price, set `budget.price_per_mtok` to use a cap.
