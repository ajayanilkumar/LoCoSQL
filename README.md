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
  generation/            # v1 generator (any LLM provider)
  eval/                  # evaluation harness (context strategies + metrics)
  analysis/              # cross-dataset statistics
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
  paper_plan.md          # ACL short-paper plan: data fixes, metrics, experiments, timeline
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

## Generation pipeline

`legacy/generate_v0.ipynb` (v0) does the following:

1. Samples a Spider/CoSQL database and a subset of its tables (2–5 tables for 20–50 turns).
2. Prompts an LLM (Gemini, JSON-schema-constrained output) with a one-shot 20-turn
   exemplar. The prompt asks for table rotation blocks, at least 5 elliptical turns, 2–3 chitchat turns,
   and returns to earlier threads.
3. **SQL validation and repair:** executes each SQL against the SQLite DB and sends failures
   back for repair.
4. **Context linter:** drops any `required_context` atom that was not introduced in an
   earlier turn.

Expected local data: `cosql_dataset/tables.json` and `cosql_dataset/database/<db_id>/<db_id>.sqlite`
(from the official CoSQL/Spider release). Put `GOOGLE_API_KEY` in a `.env` file.

```bash
pip install -r requirements.txt
```

## License

- **Code** (generator, evaluation harness, scripts): [MIT](LICENSE).
- **Data** (LoCoSQL conversations and annotations): [CC BY-SA 4.0](LICENSE-DATA). LoCoSQL is derived
  from the Spider and CoSQL databases (CC BY-SA 4.0), so the data keeps the same share-alike license.
  The Hugging Face dataset card should declare `license: cc-by-sa-4.0`.
