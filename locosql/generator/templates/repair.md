$guide

$setting# Database `$db_id`: columns and values
$schema

# Conversation so far
$history

# Turn to fix
Plan: $plan
USER: $user_query
SQL: $sql_query
$observed

# What the verifier found ($code)
$problem

# Filters that still return rows on top of this thread's current query
$conditioned

Fix this turn so that it follows the plan, its SQL executes, and it returns a non-empty result. Prefer changing the SQL or the specific value/threshold (use a verified filter) over rewriting the request. If the utterance must change (e.g. it names a value that does not exist), change only that detail: keep it short, natural, in business terms (no table or column identifiers), and keep it $style.

# Reply format
Return a JSON object with these fields:
$fields
