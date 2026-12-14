# LoCoSQL: Long-Context Conversational Text-to-SQL

LoCoSQL is a benchmark and synthetic data generator for **long, exploratory analyst
sessions** over relational databases. Each conversation runs 20–50 turns. Several
tables are interleaved, the user returns to earlier analysis threads, refers back
elliptically ("those", "that set", "apply that filter again"), and chitchat is mixed in.
Every turn is annotated with the SQL **atoms** it introduces and the atoms it
**inherits** from earlier turns. This lets you score a system on its final SQL and
also on whether it carried the right state forward.

Existing conversational Text-to-SQL corpora (SParC, CoSQL, CHASE) average about 5 turns
per dialogue and usually stay on a single question thread. LoCoSQL targets the regime where
memory, summarization, and context-selection strategies start to fail.

- Hugging Face: <https://huggingface.co/datasets/ajay-anil-kumar/LoCoSQL>
- Schemas and databases come from Spider / CoSQL (`tables.json` + SQLite files).

## Repository layout

```
locosql/                 # Python package
  llm.py                 # provider-agnostic LLM client (structured output, cache, retries, usage)
  db.py atoms.py state.py  # SQLite utils, canonical SQL atoms, dialogue-state analysis
  datasets.py            # loaders: LoCoSQL, SParC, CoSQL, MMSQL, Lost-in-Conv., BIRD-Interact, LoCoMo
  generation/            # v1 generator (plan -> realize -> validate -> annotate)
  eval/                  # evaluation harness (context strategies + metrics + CLI)
  analysis/              # cross-dataset statistics (Table 1), ellipsis classifier
results/tables/          # paper tables (committed); results/raw/ is gitignored
data/
  locosql/v0/            # v0 release: 100 conversations, 3,280 turns (+ pretty-printed sample)
  external/              # comparison datasets + Spider/CoSQL DBs (gitignored; scripts/download_external.sh)
legacy/
  generate_v0.ipynb      # notebook that produced v0 (Gemini)
scripts/
  download_external.sh   # fetches CoSQL/SParC/MMSQL/BIRD-Interact/DySQL/LiC/LoCoMo into data/external
  dataset_stats.py       # reproduces the statistics below
  validate_execution.py  # executes gold SQL against the Spider/CoSQL SQLite DBs
docs/
  literature_survey.md   # related work and positioning
  story.md               # the paper's narrative, claims and evidence status
  figures_tables.md      # tables / charts / diagrams planned for the paper
  paper_plan.md          # ACL 2027 short-paper plan: status, experiments, schedule, budget
```

## Data format

One JSON object per line (one conversation):

```jsonc
{
  "conversation_id": "GRASP_CONV_000",   // legacy prefix kept for v0 / HF compatibility
  "db_id": "world_1",                   // Spider/CoSQL database id
  "turns": [
    {
      "turn_index": 2,
      "user_query": "Which of those happened after 2018?",
      "sql_query": "SELECT * FROM race WHERE Class = 'GT3' AND Date > '2018-12-31'",
      "is_chitchat": false,
      "has_elliptical_ref": true,
      "ground_truth_atoms": {
        "entities": ["race.Date"],
        "logic":    ["race.Date > '2018-12-31'"]
      },
      "required_context": ["race", "race.Class = 'GT3'"]
    }
  ]
}
```

### Why the schema looks like this

| Field | What it holds | Why it exists |
|---|---|---|
| `sql_query` | The *complete, self-contained* SQL for the turn, with all inherited constraints folded in | Allows standard execution accuracy (EX) per turn against the Spider/CoSQL SQLite DB. A model that forgets an inherited filter gives a different result set. |
| `ground_truth_atoms.entities` | `table` / `table.column` / aggregate expressions **newly introduced** this turn | Separates what the turn *adds* from what it *inherits*, which makes per-turn state diffs possible. |
| `ground_truth_atoms.logic` | Predicates and operators (`=`, `>`, `GROUP BY`, `ORDER BY`, `LIMIT`, aggregates) **newly introduced** this turn, in `table.column` form | Schema-qualified logic atoms can be matched exactly, with no paraphrase ambiguity. Summaries and memories can be checked for whether they *preserve constraints*, not only whether they mention topics. |
| `required_context` | Atoms from **earlier turns** that are needed to write this turn's SQL | The gold **active state**. Context retrieval and memory are scored with precision/recall over this set. It also gives the *context distance* of each dependency. The generator's linter keeps only strings that literally appear in earlier turns' atoms, so this field never refers to a hallucinated antecedent. |
| `has_elliptical_ref` | The utterance resolves only through prior discourse (pronouns, "that set", "again") | Lets you slice accuracy into elliptical vs. explicit turns. Ellipsis is the main linguistic difficulty in conversational semantic parsing. |
| `is_chitchat` | Non-SQL social or meta turns (empty SQL and atoms) | Distractors. They grow the history without adding state, so summaries and memories have to *filter* as well as compress. Systems can also be tested on abstaining from SQL for these turns. |

`required_context ∪ ground_truth_atoms` is the full active state at turn *t*. An empty
`required_context` on a non-chitchat turn marks a **context reset**: a new table, or a
"teleport" back to an earlier thread that is restated from scratch.

## v0 statistics (`python scripts/dataset_stats.py`)

| Statistic | Value |
|---|---|
| Conversations / turns | 100 / 3,280 |
| Databases | 74 unique Spider/CoSQL DBs |
| Turns per conversation | 20 (31), 30 (29), 40 (21), 50 (19); mean 32.8 |
| Elliptical turns | 1,553 (47.3%) |
| Chitchat turns | 276 (8.4%) |
| Required-context atoms per SQL turn | mean 2.44, max 9 |
| Context distance (turns back to a required atom's origin) | mean 3.26, median 2, ≥5: 24.3%, ≥10: 1.8%, max 49 |
| Topic (table) switches per conversation | 3.84 |
| SQL clause coverage | JOIN 10.9%, GROUP BY 8.2%, ORDER BY 13.4%, nested 1.6% |

### Known issues in v0 (`python scripts/validate_execution.py --db-root <cosql>/database`)

- 59.3% of executable gold queries return an **empty result**. 64% of `col = 'literal'` constants
  do not occur in the database, because the generator saw the schema but not the values. This is
  being fixed in v1 (value-grounded generation and a non-empty-result check).
- 65 gold queries (3 conversations) fail to execute, and 4 `db_id`s have no CoSQL SQLite file (278 turns).
- Conversation ids still carry the legacy `GRASP_CONV_` prefix.

See [docs/paper_plan.md](docs/paper_plan.md) for the fix plan and experiments, and
[docs/literature_survey.md](docs/literature_survey.md) for related work.

## Setup

```bash
uv venv .venv && uv pip install -e ".[all]"          # or: pip install -r requirements.txt
COSQL_SRC=/path/to/cosql_dataset bash scripts/download_external.sh   # Spider/CoSQL DBs + comparison datasets
echo "OPENAI_API_KEY=..." >> .env                       # or ANTHROPIC_API_KEY / GOOGLE_API_KEY / ...
```

Models are named `provider:model`: `openai:...`, `anthropic:...`, `gemini:...`, any OpenAI-compatible
host (`openrouter:`, `together:`, `groq:`, `deepseek:`, `fireworks:`, `mistral:`, `xai:`), local
`ollama:` / `vllm:`, `compat:<model>` with `--base-url`, or `litellm:<anything>`. See `locosql/llm.py`.

## Generating LoCoSQL (v1)

```bash
python -m locosql.generation.cli --plan-only --n 2                      # inspect session plans, no LLM calls
python -m locosql.generation.cli --model openai:<model> --n 400 --workers 8 \
    --out data/locosql/v1/locosql_v1.jsonl                               # resumable; logs usage to *.meta.json
```

1. **Plan** (`generation/skeleton.py`): the session's discourse structure is planned in code. It picks
   threads over FK-connected tables, returns to earlier threads (mean distance ~14 turns), chitchat,
   override and drop edits, and which turns are elliptical. Settings: `--lengths`, `--chitchat-rate`,
   `--ellipsis-rate`, `--join-rate`.
2. **Realize** (`generation/prompts.py`): the LLM writes utterances and gold SQL chunk by chunk, given
   the schema **with sampled column values** and the conversation so far.
3. **Validate** (`generation/generator.py`): every SQL turn must parse, execute, return a **non-empty**
   result, use only its thread's tables, and (for returns) restore the target state. Failing turns are
   repaired; failing chunks are regenerated.
4. **Annotate** (`state.py`): deterministic state atoms, context dependencies with origin turn and
   distance, threads, switches and returns.

v1 turns add `turn_type`, `thread_id`, `return_to_turn`, `planned_elliptical`, `state_atoms`,
`context_dependencies` ([{atom, origin_turn, distance}]), `is_topic_switch`, `is_return` and `result`
(row count + hash) to the v0 fields. `legacy/generate_v0.ipynb` is the notebook that produced v0.

## Evaluating models

```bash
python -m locosql.eval.cli run --dataset locosql_v1 --split test --model openai:<model> --strategy window-4
python -m locosql.eval.cli run --dataset locosql_v1 --split test --model openai:<model> --strategy rsum \
    --judge-model openai:<judge> --judge-rate 0.2
python -m locosql.eval.cli report results/raw/*.jsonl    # -> results/tables/main_results.md
python -m locosql.analysis.dataset_metrics --execute     # -> results/tables/dataset_comparison.md
```

Strategies: `none`, `full`, `window-K`, `rsum` (recursive summary), `bm25-K`, `rewrite` (CQR-style),
`oracle` (gold required context). Metrics: execution accuracy overall, **by turn position** and **by
dependency distance**; on elliptical vs. explicit turns, topic returns and switches; **stale-filter rate**
(filters wrongly carried over from earlier state); state precision/recall; chitchat abstention; and
**summary constraint recall** (SCR), with its correlation with EX compared against an LLM-judge score.

```bash
.venv/bin/python -m pytest -q        # offline tests (fake LLMs; needs the CoSQL DBs for some)
```

## License

- **Code** (generator, evaluation harness, scripts): [MIT](LICENSE).
- **Data** (LoCoSQL conversations and annotations): [CC BY-SA 4.0](LICENSE-DATA). LoCoSQL is derived
  from the Spider and CoSQL databases (CC BY-SA 4.0), so the data keeps the same share-alike license.
  The Hugging Face dataset card should declare `license: cc-by-sa-4.0`.
