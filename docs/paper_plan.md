# LoCoSQL: ACL Short Paper Plan

*Drafted 2026-12-14. Target: ACL 2027 short paper (4 pages + references + limitations) through
ARR, aiming for the ~February 2027 cycle (**confirm the exact deadline on the ARR site**). Track:
Resources & Evaluation, with Dialogue & Interactive Systems as second choice.*

## 0. One-paragraph pitch

LLM analysts work in long, wandering sessions: filter, drill down, switch tables, chat, come back
("go back to those West-region sales, apply the $500 filter again"). Conversational Text-to-SQL
benchmarks stop at about 3–5 turns on a single thread. Memory benchmarks score free-text QA with LLM
judges. **LoCoSQL** is a benchmark and generator of 20–50 turn analyst sessions over 74 Spider/CoSQL
databases, with gold per-turn *active-state* annotations. It shows that (i) every context strategy
degrades with session length and dependency distance, (ii) long-range ellipsis and topic returns are
where models fail, and (iii) summaries that look fluent silently drop constraints. Atom-level state
recall predicts this, with no judge required.

## 1. Current state (audit of v0, 2026-12-14)

Statistics from `scripts/dataset_stats.py`; execution audit from
`scripts/validate_execution.py --db-root <cosql>/database`.

| | v0 | Comment |
|---|---|---|
| Conversations / turns | 100 / 3,280 | Mean 32.8 turns; 20/30/40/50 split 31/29/21/19 |
| DBs | 74 Spider/CoSQL | 4 DBs (`advising`, `icecream_shop`, `provider_1`, `student_assignments`) are **not** in CoSQL: 278 turns can't be executed |
| Elliptical / chitchat turns | 47.3% / 8.4% | |
| Context distance | mean 3.26, median 2, ≥5: 24%, ≥10: 1.8% | Long-range tail is thin; v1 should increase it on purpose |
| Gold SQL executes | **97.6%** (65 failures in 3 convs) | Several failures are prose returned by `repair_sql` ("Based on…") |
| **Gold result empty** | **59.3%** (CoSQL dev: 1.5%) | **Blocker.** An empty gold result makes EX trivially satisfiable |
| Equality literals absent from DB | **64%** | Root cause: the generator sees only the schema, never values |
| SQL complexity | JOIN 10.9%, GROUP BY 8.2%, nested 1.6% | Easier than CoSQL; reviewers will notice |
| Utterance length | 6.0 words (CoSQL: ~11) | Terse; check naturalness with humans |
| IDs | `GRASP_CONV_xxx` | Rename to `LoCoSQL_xxx` in v1 |
| License | repo CC0, HF Apache-2.0, sources CC BY-SA 4.0 | **Must align**: derived DBs and SQL should be CC BY-SA 4.0 |

Pilot evidence (archived GRASP experiments, 5 convs / 158 turns; **not reportable**, direction only):
full context underperformed a 4-turn sliding window on state F1, general-purpose memory (Mem0,
KG memories) almost entirely lost SQL constraints, and semantic-similarity retrieval failed on
topic-return turns. Expect these to replicate at scale.

## 2. Plan of action

### Phase A: Fix and scale the data (weeks 1–3) ← highest priority
1. **Value grounding:** put sampled distinct values per column (`SELECT DISTINCT col … LIMIT 20`) into
   the generation prompt.
2. **Validation loop:** reject or repair any turn whose gold SQL (a) fails, (b) returns an empty result,
   or (c) whose repair output is not SQL (parse it with `sqlglot`). Allow at most 2 repair rounds,
   otherwise regenerate the conversation.
3. **Atom/SQL consistency check:** every `logic` atom in `required_context ∪ ground_truth_atoms` must
   show up in the parsed SQL (sqlglot AST), and every WHERE predicate in the SQL must be covered by
   some atom.
4. **Controllable difficulty dials:** `num_turns`, `num_tables`, `ellipsis_rate`, `chitchat_rate`,
   `min_return_distance` (force some topic returns ≥10 turns back), `join_rate`. Log the dials per
   conversation.
5. **New per-turn fields (backwards compatible):** `turn_type ∈ {new_thread, refine, return, chitchat,
   override}`, `return_to_turn` (for topic returns), `gold_result_hash`. These make the analysis slices
   exact instead of heuristic.
6. **Diversify the generator:** produce v1 with two generator families (e.g. Gemini + one other) so
   that one model family is not both author and evaluated system. Report results by generator.
7. **Scale:** about 300–500 conversations (~10–15k turns). Split dev/test by DB so the test set has
   unseen databases.
8. Use only DBs present in the CoSQL release (or ship the missing SQLite files).

### Phase B: Human validation (weeks 3–4)
- Two annotators on a stratified sample of **~300 turns** (about 10 conversations end to end, plus
  random turns). Label: SQL correct for the intent given the history (yes/no), `has_elliptical_ref`
  agreement, `required_context` complete/precise, naturalness (1–5), and whether chitchat is
  distinguishable from SQL turns. Report Cohen's κ and the percentage judged correct.
- Use the human ellipsis labels to **calibrate an LLM ellipsis classifier**, then run that classifier
  on SParC / CoSQL / MMSQL for the cross-dataset comparison (E1).

### Phase C: Experiments (weeks 4–7). See §3.

### Phase D: Writing (weeks 6–9)
4 pages: intro (1/2), dataset and generator (1), metrics (1/2), experiments (1.5), analysis (1/2).
Appendix: full prompts, generator dials, annotation guidelines, dataset card, extra results.

## 3. Metrics

**Dataset-level (to compare benchmarks; computed the same way for every dataset):**
| Metric | Definition |
|---|---|
| Turns per dialogue | mean / max |
| Context-dependent turn rate | Proportion of turns whose gold SQL needs earlier turns (LoCoSQL: `required_context ≠ ∅`; others: LLM classifier or DIR rewrite ≠ original) |
| Ellipsis density | Proportion of turns with elliptical reference (calibrated classifier) |
| **Dependency distance** | Turns between a dependent turn and the antecedent it needs: mean / p90 / max |
| Thread count and **return rate** | Distinct table-threads per dialogue; proportion of turns returning to a thread left earlier |
| Distractor ratio | Proportion of non-SQL turns |
| Active-state size | \|required_context ∪ gt_atoms\| per turn (how much state must be held) |

**System-level (to benchmark models and memory strategies):**
| Metric | Definition | Why it matters |
|---|---|---|
| **Turn EX** | Execution accuracy per SQL turn (result-set match; gold must be non-empty) | Standard; comparable to prior work |
| **EX@position curve** | EX by turn-index bucket (1–10, 11–20, …, 41–50) | Shows degradation over the session |
| **EX@distance** | EX bucketed by the max dependency distance of the turn | Separates memory failures from SQL difficulty |
| **Ellipsis gap** | EX(explicit) − EX(elliptical) | Linguistic difficulty |
| **Return-turn EX** | EX on `turn_type = return` | Topic return (re-instating an old thread) |
| **State recall / precision (S-R, S-P)** | Gold active-state atoms recovered in the predicted SQL (parsed into atoms) | Attributes errors to missing context (R) vs **contaminated context** (P) |
| **Carry-over hallucination rate** | Proportion of turns whose predicted SQL contains an atom from history that is *not* in the gold active state (stale filter applied after a switch or reset) | The "hallucination over long conversations" story; ties to MemoryAgentBench selective forgetting |
| **Chitchat abstention** | Proportion of chitchat turns where the system correctly emits no SQL | Distractor handling (cf. MMSQL "improper") |
| **Summary constraint recall (SCR)** | For memory/summary methods: proportion of gold active-state atoms recoverable from the memory text (exact match after normalization; LLM-judge only as a secondary check) | Judge-free summarization faithfulness |
| **Cost** | Context tokens per turn; EX per 1k tokens | Efficiency frontier |

## 4. Experiments (short-paper scope; E1–E4 are core, E5 is if space allows)

**E1. Benchmark comparison (Table 1).** Dataset-level metrics for SParC, CoSQL, CHASE (from the paper),
MMSQL, EnterpriseMem-Bench, DySQL-long, BIRD-Interact (where data is released), plus LoCoSQL.
Expected headline: about 10× longer, much larger dependency distance, the only one with topic returns
and distractors, and the only one with atom-level state labels.

**E2. Context strategies × models (main result).**
- Models: 2 open-weight (e.g. Qwen3 family, 8B and ~32B), 2–3 frontier API models from *different* families
  than the generator, plus the generator family flagged separately.
- Strategies: (1) **no history**, (2) **full history**, (3) **sliding window** k ∈ {2, 4, 8},
  (4) **recursive summary** (RSum), (5) **retrieval** (top-k earlier turns, BM25 and embedding),
  (6) **memory system** (Mem0, and A-MEM if time allows), (7) **question rewriting** (CQR / Laban-style
  mediator: rewrite the turn into a self-contained question, then parse),
  (8) **oracle state** (gold `required_context` given as text, an upper bound that isolates memory from SQL skill).
- Report Turn EX, S-R/S-P, carry-over rate, tokens.
- Expected story: the gap between oracle and the best realistic strategy is *the memory gap*. Full
  history < oracle and degrades with length; windows fail on returns; summaries fail on constraint recall.

**E3. Where it breaks (analysis figure).** EX@position and EX@distance curves for the strategies above.
Slices: elliptical vs explicit, return turns, turns right after chitchat.

**E4. Summarization faithfulness.** For RSum and Mem0 memories, compute SCR every turn. Show that
(a) SCR decays with session length, (b) **SCR correlates with downstream EX** (point-biserial / logistic),
and (c) LLM-judge "summary quality" scores correlate *less* with EX than SCR does. That is the NLP
contribution: a cheap reference-based faithfulness metric for task-oriented summaries.

**E5. Controllable difficulty (generator validity).** Generate small slices while varying one dial
(length 20→50, chitchat 0→20%, return distance 5→20) and show a monotonic EX drop for a fixed strategy.
This shows the generator is a stress-testing tool as well as a fixed test set.

**Ablation (cheap, high value):** remove chitchat turns from the history and re-run E2 for 2 strategies.
The ΔEX measures distractor cost.

## 5. Reviewer risks and mitigations

| Risk | Mitigation |
|---|---|
| "Synthetic, unnatural" | Human naturalness ratings; side-by-side sample against CoSQL; limitations section; generator released |
| "Empty or incorrect gold" | Phase A validation loop; report the post-fix audit (target <3% empty, 100% execute) |
| "Generator bias" | Two generator families; report EX by generator; exclude same-family evaluations from the headline |
| "SQL too easy" | Raise `join_rate`; report EX on the no-history and oracle-state conditions to show that difficulty comes from *context*, not SQL |
| "Overlaps EnterpriseMem-Bench / BIRD-Interact" | E1 table: length, dependency distance, returns, atom-level labels, cross-domain (74 DBs vs 3) |
| "Atoms are ad hoc" | Define the atom grammar formally (entity / predicate / aggregate / grouping / ordering / limit) and parse with sqlglot; release the parser |
| License | Release under CC BY-SA 4.0 to match Spider/CoSQL; update the HF card |

## 6. Timeline (assumes a mid-Feb 2027 ARR deadline; adjust when confirmed)

| Week | Dates | Deliverable |
|---|---|---|
| 1 | Dec 15–21 | Value-grounded generator, validation loop, sqlglot atom checker; regenerate 20 convs and audit |
| 2 | Dec 22–28 | Difficulty dials and new fields; second generator family; start the 300–500 conv run |
| 3 | Dec 29–Jan 4 | Finish v1, dev/test split, stats; annotation guidelines |
| 4 | Jan 5–11 | Human validation (300 turns, κ); E1 dataset comparison |
| 5–6 | Jan 12–25 | E2 + E3 (models × strategies) |
| 7 | Jan 26–Feb 1 | E4 summarization faithfulness, E5 dials, chitchat ablation |
| 8–9 | Feb 2–15 | Writing, figures, HF v1 release with dataset card, submit |

## 7. Immediate next steps

1. Decide on the license (proposed: CC BY-SA 4.0 for data, MIT/Apache for code).
2. Implement Phase A items 1–3 in a `locosql/` package (generator + validator as scripts, not only a notebook).
3. Pin the model list and budget for E2 (about 12k turns × 8 strategies × 5 models; estimate API cost before running).
