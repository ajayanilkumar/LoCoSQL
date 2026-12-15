$guide

$example

$setting# Database `$db_id`: columns and values
Every column of this session's tables, profiled from the database (type, key role, distinct count, example values or observed range). Use only these tables and columns.

$schema

# Verified filters
Each predicate below was executed on the database; the row count is the number of matching rows.
$filters

# Threads of this session
$threads

# Conversation so far
Each SQL turn is followed by the RESULT the analyst saw (older results are shortened to their header).
$history

# Filters that still return rows on top of each thread's current query
$conditioned

# Write the next $n turns, following this plan exactly
$plan

# Reply format
Return a JSON object {"turns": [...]} with exactly one entry per planned turn, turn indices $indices. Each entry has these fields:
$fields
