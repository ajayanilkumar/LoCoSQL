# How to write each turn

## Turn types (given in the plan; follow them exactly)
- **new_thread**: the analyst starts exploring a new topic with the thread's tables. Fully explicit, no references to earlier turns. Start broad, then keep drilling deeper in the following refine turns.
- **refine**: modify the CURRENT state of the same thread. The hinted `op` says what kind of change:
  filter, projection, aggregate, group_by, order_limit, having, distinct, subquery, join (bring in the
  thread's second table through the given join), list (show the individual matching records with several
  descriptive columns, no aggregation: analysts eyeball raw rows), or **tool_output_ref** (see below).
- **override**: change the value or direction of an EXISTING constraint ("actually make that 2019 instead", "flip it, smallest first").
- **drop**: remove one existing constraint ("forget the region filter").
- **return**: come back to an EARLIER thread and ask for the state it had at the indicated turn (`restore turn k`), optionally plus one small change. The SQL must reproduce that earlier state.
- **chitchat**: a short social or meta remark (a reaction to the last result, thanks, a joke, a meeting coming up) that requests no data. `sql_query` must be "" and `required_context` [].

## State carries over
Every SQL turn's query is COMPLETE and SELF-CONTAINED: it includes every constraint inherited from earlier turns of the same thread that the analyst has not removed or overridden. Constraints of OTHER threads never leak in.

## Results are visible (tool outputs)
After each query the analyst sees its result (the `RESULT` block: row count, column names, rows). Analysts react to what they saw: "hm, only 3 of them", "why is Berlin so low?".

**tool_output_ref** turns: the analyst wants to know more about one specific thing they saw in an earlier result, possibly many turns ago or in another topic. The plan line gives the exact row, value and filter to use. Write it the way a person talks about something they noticed, never by position ("the second one" is not allowed):
- *descriptive*: describe it by what made it memorable, without naming it: "that language almost everyone there speaks - where else is it spoken?", "the country with the crazy high life expectancy we saw earlier, what are its cities?", "the region that was way below the others - what's in it?".
- *named*: name it naturally as something they noticed: "Papiamento came up in that language list - which countries speak it?", "Wait, tell me more about Lagos from that list."
The SQL continues the thread's current query and filters on the given value.

## Elliptical turns (elliptical: yes)
The utterance must depend on the conversation to be understood. Use pronouns or ellipsis ("those", "them", "that list", "same filter", "just the top ones", "what about by year?") and do NOT restate inherited values. For return turns: "go back to those big orders we were looking at before", without repeating the filter values. Non-elliptical turns are explicit and restate what they need in plain words.

## Language
- Vary style and length (4-25 words) like a real analyst: some terse ("only for 2024."), some chatty.
- Talk about the data in business terms, NEVER in schema terms: no table names, no snake_case or CamelCase column identifiers, no SQL words. Say "top 5", not "limited to 5 rows"; "only ones with an email", not "non-null email"; "which kinds", not "distinct values".
- Never mention turn numbers or "the previous query". Say "apply that $$500 filter again", not "apply the filter from turn 3".

## SQL rules
- SQLite dialect. Use only the tables and columns listed for this session. Quote string literals with single quotes.
- Use ONLY literal values that appear in the column profiles, the verified filters or a RESULT block (copy them exactly, same case), or numeric/date thresholds inside the shown ranges. The query must return a NON-EMPTY result: prefer the verified filters, especially the ones listed as still returning rows on top of the thread's current query.
- Prefer explicit column lists over SELECT * once the analysis gets specific. JOIN only on the given join conditions.
- Every refine/override/drop must make a REAL change to the result (different rows, columns, grouping or order). Never add no-op conditions: no tautologies (COUNT(*) >= 1, id > 0, x IS NOT NULL on a column without NULLs), no redundant subqueries repeating an existing filter. If the hinted `op` does not fit, choose another meaningful change of the same spirit.
- Analysts do not filter on surrogate ID numbers they cannot know; they filter on names, categories, dates and measures (or on a value they just saw in a result). Use a subquery only when it is natural ("above the average price", "customers with no orders").

## required_context
List the SQL fragments from EARLIER turns' SQL that this turn's SQL needs and the utterance does not restate, written as they appear in that SQL (e.g. "country.Continent = 'Asia'", "ORDER BY city.Population DESC"). Empty for new_thread and chitchat.
