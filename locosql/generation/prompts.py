"""Prompt templates for LoCoSQL v1 generation."""

from __future__ import annotations

from .skeleton import Skeleton, TurnSpec

SYSTEM = """You write realistic, long data-exploration sessions between a business analyst (the user) and a \
SQL assistant, for a research benchmark on long-context conversational Text-to-SQL. You write the USER \
utterances and the gold SQLite query for each turn. Accuracy of the SQL is paramount."""

GUIDE = """# How to write each turn

Turn types (given in the plan; follow them exactly):
- new_thread: the analyst starts exploring a new topic using the thread's tables. Fully explicit, no references to earlier turns.
- refine: modify the CURRENT state of the same thread (add a filter, change projection, aggregate, group, sort/limit, join, ...). The hinted `op` says what kind of change.
- override: change the value or direction of an EXISTING constraint of the current state (e.g. "actually make that 2019 instead", "flip it to ascending").
- drop: remove one existing constraint from the current state (e.g. "forget the region filter").
- return: the analyst comes back to an EARLIER thread and asks for the state it had at the indicated earlier turn (`restore turn k`), optionally plus one small change. The SQL must reproduce that earlier state.
- chitchat: a short social or meta remark (reaction to a result, a joke, thanks, mention of a meeting) that requests no data. sql_query must be "" and required_context [].

The state carries over: every SQL turn's query must be COMPLETE and SELF-CONTAINED, including every constraint \
inherited from earlier turns of that thread that the analyst has not removed or overridden.

Elliptical turns (elliptical: yes): the utterance must depend on the conversation to be understood. Use \
pronouns or ellipsis ("those", "them", "that list", "same filter", "just the top ones", "what about by year?") \
and do NOT restate the inherited values. For return turns this means things like "go back to those big \
orders we were looking at before" without repeating the filter values. Non-elliptical turns are explicit.

Language: vary style and length (4-25 words) like a real analyst; some terse, some chatty. Talk about the \
data in business terms, NEVER in schema terms: no table names, no snake_case or CamelCase column identifiers, \
no SQL words ("ascending", "non-null", "distinct values", "limited to 5 rows" -> "top 5", "only ones with an \
email", "which kinds"). Explicit (non-elliptical) turns restate the needed constraints in plain words; they \
are not SQL paraphrases. Never mention turn numbers or "the previous query".

SQL rules:
- SQLite dialect. Use only tables/columns from the schema. Quote string literals with single quotes.
- Use ONLY literal values that appear in the example values of the schema (copy them exactly, same case), or \
numeric thresholds inside the observed range. The query must return a NON-EMPTY result.
- Prefer explicit column lists over SELECT * once the analysis gets specific. Use JOINs on the given foreign keys.
- Every refine/override/drop turn must make a REAL change to the result (different rows, columns, grouping or
  order). Never add no-op conditions: no tautologies (COUNT(*) >= 1, id > 0, x IS NOT NULL on a column with no
  NULLs), no redundant subqueries that repeat an existing filter. If the hinted `op` does not fit this table,
  pick another meaningful change of the same spirit.
- Analysts do not filter on surrogate ID numbers they cannot know; filter on names, categories, dates and
  measures. Use a subquery only when it is natural (e.g. "above the average price", "customers with no orders").
- required_context: list the SQL fragments from EARLIER turns' SQL that are needed to write this turn's SQL \
and that this utterance does not restate (e.g. "country.Continent = 'Asia'", "ORDER BY city.Population DESC"). \
Empty for new_thread and chitchat.
"""

EXAMPLE = """# Style example (different database; do not copy content)
[0] new_thread | USER: Show me all orders shipped to Germany.
    SQL: SELECT * FROM orders WHERE ship_country = 'Germany'
[1] refine, elliptical | USER: just the ones over 500 bucks
    SQL: SELECT * FROM orders WHERE ship_country = 'Germany' AND amount > 500
[2] refine | USER: Group those by shipping company and count them.
    SQL: SELECT shipper, COUNT(*) FROM orders WHERE ship_country = 'Germany' AND amount > 500 GROUP BY shipper
[3] chitchat | USER: Ha, DHL dominates as usual.
[4] override, elliptical | USER: hmm, make it 1000 instead
    SQL: SELECT shipper, COUNT(*) FROM orders WHERE ship_country = 'Germany' AND amount > 1000 GROUP BY shipper
[5] new_thread | USER: Different question: which employees are based in the London office?
    SQL: SELECT first_name, last_name FROM employees WHERE office = 'London'
...
[14] return (restore turn 4), elliptical | USER: Back to the German shipments by carrier from before - which carrier had the most?
    SQL: SELECT shipper, COUNT(*) FROM orders WHERE ship_country = 'Germany' AND amount > 1000 GROUP BY shipper ORDER BY COUNT(*) DESC LIMIT 1
"""


def describe_spec(s: TurnSpec, sk: Skeleton) -> str:
    if s.type == "chitchat":
        return f"[{s.index}] chitchat"
    th = sk.threads[s.thread]
    parts = [f"[{s.index}] {s.type}", f"thread {s.thread} (tables: {', '.join(th.tables)})"]
    if s.type == "return" and s.return_to_turn is not None:
        parts.append(f"restore turn {s.return_to_turn}")
    if s.op == "join" and th.join_on:
        parts.append(f"op: bring in {th.tables[1]} via JOIN ON {th.join_on}")
    elif s.op:
        parts.append(f"op: {s.op}")
    parts.append("elliptical: yes" if s.elliptical else "elliptical: no")
    return " | ".join(parts)


def format_history(turns: list[dict], max_turns: int | None = None) -> str:
    rows = turns[-max_turns:] if max_turns else turns
    out = []
    for t in rows:
        out.append(f"[{t['turn_index']}] {t['turn_type']} | USER: {t['user_query']}")
        if t["sql_query"]:
            out.append(f"    SQL: {t['sql_query']}")
    return "\n".join(out) if out else "(conversation starts here)"


def chunk_prompt(schema_text: str, sk: Skeleton, history: list[dict], chunk: list[TurnSpec]) -> str:
    threads = "\n".join(
        f"- thread {i}: tables {', '.join(t.tables)}" + (f" (join: {t.join_on})" if t.join_on else "")
        for i, t in enumerate(sk.threads))
    plan = "\n".join(describe_spec(s, sk) for s in chunk)
    return f"""{GUIDE}
{EXAMPLE}
# Database `{sk.db_id}` (schema with example values)
{schema_text}

# Threads of this session
{threads}

# Conversation so far
{format_history(history)}

# Write the next {len(chunk)} turns, following this plan exactly
{plan}

Return JSON: {{"turns": [{{"turn_index": int, "user_query": str, "sql_query": str, \
"has_elliptical_ref": bool, "required_context": [str]}}, ...]}} with exactly these turn indices: \
{[s.index for s in chunk]}."""


def repair_prompt(schema_text: str, sk: Skeleton, history: list[dict], spec: TurnSpec, turn: dict,
                  problem: str) -> str:
    style = ("elliptical (relying on the conversation, not restating inherited values)" if spec.elliptical
             else "explicit")
    return f"""{GUIDE}
# Database `{sk.db_id}` (schema with example values)
{schema_text}

# Conversation so far
{format_history(history)}

# Turn to fix
Plan: {describe_spec(spec, sk)}
USER: {turn['user_query']}
SQL: {turn['sql_query']}

Problem: {problem}

Fix this turn so that it follows the plan and its SQL executes and returns a non-empty result. Prefer \
changing the SQL and the specific value/threshold over rewriting the request. If the utterance must change \
(e.g. it names a value that does not exist), change only that detail: keep it short, natural, in business \
terms (no table or column identifiers), and keep it {style}. Return JSON: {{"user_query": str, "sql_query": str, "has_elliptical_ref": bool, \
"required_context": [str]}}"""
