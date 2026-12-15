# LoCoSQL generator

Turns a run config (YAML) into LoCoSQL conversations (JSONL), one validated `Conversation` per line.
Only `run` calls an LLM API. Every other command works offline against the SQLite databases.

```bash
C=locosql/generator/configs/pilot.yaml
python -m locosql.generator.cli plan     --config $C            # session plans
python -m locosql.generator.cli preview  --config $C --save p.md  # the exact first prompt + response schema
python -m locosql.generator.cli estimate --config $C            # tokens and USD before spending anything
python -m locosql.generator.cli run      --config $C            # generate (paid; stops at budget.max_usd)
python -m locosql.generator.cli verify   data/locosql/v1/pilot.jsonl --show   # re-execute every gold query
python -m locosql.generator.cli schema                          # write schema/*.schema.json
```

Override any config key without editing the file: `--set n=4 budget.max_usd=0.5 model=openai:gpt-5.5`.
Runs are resumable (finished ids are skipped), failures go to `*.failures.jsonl`, and real token use and
cost are appended to `*.meta.json`. Responses are cached in `.cache/llm`, so a rerun is free.

## Folder

| File | Role |
|---|---|
| `configs/*.yaml` | **Input.** Model, size, budget, difficulty dials, prompting knobs (`pilot`, `main`, `reference_gpt55`, `local_ollama`) |
| `schemas.py` | **Every field name.** API structured output (`TurnDraft`, `ChunkDraft`, `TurnFix`) and the dataset record (`Conversation` > `Turn` > ...) |
| `schema/*.schema.json` | The same models exported as JSON Schema |
| `templates/*.md` | Prompt text: `system`, `guide`, `example`, `chunk`, `repair` (`$name` placeholders) |
| `skeleton.py` | Plans each session in code: threads, returns, chitchat, overrides, drops, elliptical turns, result references |
| `grounding.py` | Injections: column profiles with values/ranges, executed WHERE clauses with row counts, filters re-verified on each thread's current query |
| `verifier.py` | Runs every gold query; rejects empty results, wrong tables, unrestored returns, no-op edits and broken result references |
| `pipeline.py` | plan -> ground -> write -> verify -> repair -> annotate |
| `budget.py` | USD prices and the spending cap |
| `config.py`, `cli.py` | YAML loading and the commands above |

## Pipeline

1. **Plan.** `skeleton.plan_session` fixes every turn's type, thread, elliptical flag, edit hint (`op`) and
   return target in code, so turn-type labels are exact rather than LLM-assigned.
2. **Ground.** For the session's tables: a profile of every column (type, key role, distinct count, example
   values or observed range), and candidate WHERE clauses that have been executed, with their row counts.
   Before each chunk, those filters are re-run on top of each thread's current query, and the ones that
   still return rows are listed.
3. **Write.** The LLM realizes up to `chunk_size` planned turns per call. It sees the conversation so far
   **with each query's result** (the last `full_results` turns show `preview_rows` rows; older ones show a
   header only). The reply must validate against `ChunkDraft`.
4. **Verify and repair.** `Verifier.verify` executes each gold query. A failing turn goes back to the
   model with the verifier's code and message, what the query returned, and the filters that still return
   rows (`TurnFix`, up to `max_repairs`). A chunk that cannot be fixed is regenerated (`max_chunk_retries`).
5. **Annotate.** `locosql.state.analyze` derives state atoms, context dependencies (origin turn, distance),
   topic switches and returns. The verifier supplies result dependencies. The record is built as
   `schemas.Conversation`, so it always matches the schema.

### Tool outputs and result references

Each SQL turn stores its tool output (`result.columns`, `result.rows`, `result.num_rows`, `result.hash`), so
a conversation can be replayed as user / SQL / result turns. A planned `result_ref` turn (`dials.result_ref_rate`)
points at a value **shown in an earlier result** without naming it ("drill into the second one"). The
verifier accepts it only if:

- its SQL filters on a value that appears in that result's rows;
- that value is not already in the referenced query or in the thread's current query; and
- the utterance does not name the value.

These turns are recorded in `result_dependencies` as `{value, origin_turn, row, column, distance}`. Neither
the utterance nor any earlier SQL contains the value, so a memory that keeps only the SQL cannot answer them.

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
| `conversation_id`, `version`, `db_id`, `split` | Identity; the split is assigned per database |
| `generator` | `model`, `seed`, `repairs`, `chunk_retries`, `usage {calls, input_tokens, output_tokens, cost_usd}` |
| `plan` | `dials` and `threads [{tables, join_on}]` |
| `turns[]` | See below |

| Turn field | Source | Meaning |
|---|---|---|
| `turn_index`, `turn_type`, `thread_id`, `return_to_turn` | plan | Position, discourse move (`new_thread`, `refine`, `override`, `drop`, `return`, `chitchat`), topic thread, restored turn |
| `planned_elliptical`, `planned_op`, `result_ref_turn` | plan | What the planner asked for |
| `user_query`, `sql_query`, `has_elliptical_ref`, `required_context` | LLM | Utterance, gold SQL, LLM labels (`required_context` keeps only fragments found in earlier gold SQL) |
| `is_chitchat` | plan | No data request |
| `result {num_rows, columns, rows, hash}` | verifier | Tool output of the gold query (preview rows + hash of all rows) |
| `result_dependencies [{value, origin_turn, row, column, distance}]` | verifier | Values taken from an earlier result |
| `state_atoms`, `ground_truth_atoms {entities, logic}` | state.py | Canonical SQL atoms: the whole state, and the part new at this turn |
| `context_dependencies [{atom, origin_turn, distance}]` | state.py | Inherited atoms the utterance does not restate, and how far back they come from |
| `is_topic_switch`, `is_return` | state.py | Thread changes |
| `repairs`, `repair_log`, `flags` | pipeline | Repair count, verifier codes that caused them, quality warnings |

## Cost

`estimate` uses constants from the December 2026 test runs. Real cost depends on reasoning effort and repair
rates, so run the pilot first and read `pilot.meta.json`. Prices in `budget.py` and the configs are from
2026-12-15; check your provider's pricing page.

| Config | Model | Conversations | Estimate | Cap |
|---|---|---|---|---|
| `pilot.yaml` | gpt-5.4-mini, low reasoning | 8 | ~$0.7 | $1 |
| `main.yaml` | gpt-5.4-mini, low reasoning | 80 | ~$6.8 | $7 |
| `reference_gpt55.yaml` | gpt-5.5, low reasoning | 3 | ~$1.7 | $2 |
| `local_ollama.yaml` | any local model | 2 | free | none |

Any provider works: set `model` to `anthropic:...`, `gemini:...`, `openrouter:...`, `together:...`,
`ollama:...`, `vllm:...` or `compat:<model>` with `base_url` (see `locosql/llm.py`). For a model without a
built-in price, set `budget.price_per_mtok` to use a cap.
