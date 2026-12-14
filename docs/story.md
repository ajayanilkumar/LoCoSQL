# LoCoSQL: the paper's story (living document)

*Started 2026-12-14. Built from [literature_survey.md](literature_survey.md) and the measured
[dataset comparison](../results/tables/dataset_comparison.md). ✅ = evidence in hand, ⏳ = experiment
pending, 📚 = needs a citation check. Add to it as the literature search continues.*

---

## Title candidates
1. **LoCoSQL: Benchmarking Long-Horizon State Tracking in Conversational Text-to-SQL**
2. Lost in the Session: Long Analyst Conversations Break Text-to-SQL Memory
3. Remember the Filter: A Benchmark for Long-Context Conversational Text-to-SQL

## The claim in one sentence
LLM Text-to-SQL systems are evaluated on 3–5-turn conversations, but real analysts work in long
sessions that switch tables, come back to earlier threads and refer back elliptically. In that
regime every context strategy loses or contaminates query state, and a cheap constraint-level
check of the memory predicts those failures better than an LLM judge.

## The gap (three research lines that each miss part of it)
1. **Conversational Text-to-SQL is short.** SParC, CoSQL, CHASE and MMSQL average **2.9–5.4 turns**
   (✅ measured: SParC 2.85, CoSQL 3.44, CoSQL full dialogs 5.18, MMSQL 5.42). Almost no dependency
   reaches back 10+ turns (✅ 0% in all four), and topic returns are essentially absent (✅ 0–0.06 per dialogue).
   The newer interactive benchmarks (BIRD-Interact, DySQL-Bench, TIDE-Bench) study clarification, intent
   drift and CRUD, not long-horizon state 📚. EnterpriseMem-Bench studies memory, but its sessions are
   about 4.7 turns over 3 domains 📚.
2. **Memory benchmarks are judged, not executed.** LoCoMo, LongMemEval and MemoryAgentBench score free-text
   answers, often with LLM judges 📚. Recent work shows conversational-memory scores do not transfer to
   agentic settings where memory has to drive actions 📚 (arXiv 2611.35997).
3. **Summarization and compression lack a reference for "what must be kept".** Recursive summarization
   (Wang et al.) is judged on consistency. Agent-compression work (ACON, CompAct-Bench, the UCSD survey)
   names in-compression information loss as an open evaluation problem 📚.

**LoCoSQL sits where the three meet:** long sessions (20–50 turns), executable ground truth, and per-turn
gold **state** (which constraints are in force and where each was introduced).

## Contributions (4-page budget: one sentence each in the intro)
1. **Benchmark.** LoCoSQL v1: ~400 sessions (~13k turns) over ~110 Spider/CoSQL databases, with
   value-grounded, execution-verified gold SQL and deterministic state annotations ⏳.
2. **Plan-then-realize generator.** The discourse structure (threads, returns, chitchat, overrides,
   drops, elliptical turns) is planned in code and an LLM realizes it. Turn-type labels are exact and
   difficulty is controllable; it works with any LLM provider ✅ (code).
3. **Uniform, judge-free dialogue-state measures** that apply to any conversational SQL dataset: context
   dependence, dependency distance, topic switch and return, state size ✅ (Table 1 computed for 6 datasets).
4. **New evaluation lenses.** EX by turn position and by dependency distance, the **stale-filter rate**
   (hallucinated carry-over), and **summary constraint recall (SCR)**, a reference-based faithfulness
   score for memories ✅ (code) ⏳ (results).
5. **Findings** ⏳ (expected; confirm with experiments):
   - all strategies degrade with session length and dependency distance; the oracle-state gap is the
     "memory gap";
   - full history is not the best strategy: long contexts with distractors cause stale filters
     (pilot evidence from the archived GRASP experiments: full context < 4-turn window);
   - topic returns and elliptical turns are where systems fail;
   - SCR predicts downstream EX better than a holistic LLM-judge score of the same summary.

## Why this is an NLP paper (not only a database paper)
- **Discourse phenomena at long range:** ellipsis and anaphora whose antecedent is many turns back;
  topic shift and **topic return** (discourse structure); distractor turns. LoCoSQL measures how these
  affect meaning in an executable setting.
- **Summarization faithfulness with a reference:** constraint-level state turns "did the summary keep
  what matters?" into a judge-free, reproducible measure. It contributes to summarization evaluation,
  not only to Text-to-SQL.
- **Dialogue state tracking:** atom-level state is a DST formulation for analytical dialogue (compare
  CoSQL's SQL-grounded DST track).

## Narrative arc (section by section)
1. **Intro.** An analyst session vignette (Figure 1): West-region sales → filters → switch to
   employees → chitchat → "back to those big sales, same filters". Today's benchmarks stop at turn 3;
   LoCoSQL starts where they stop. Contributions list.
2. **LoCoSQL.** Plan-then-realize generation (diagram in appendix); value grounding and validation
   (v0 → v1 quality table in appendix); annotation definitions (state atoms, required context,
   distance, threads); statistics against prior datasets (Table 1).
3. **Evaluation lenses.** EX@position, EX@distance, stale-filter rate, SCR. Defined in half a column.
4. **Experiments.** Models × strategies (Table 2), degradation curves (Figure 2), SCR vs. LLM judge
   (Figure 3 or a small table).
5. **Analysis.** Elliptical vs. explicit; returns; chitchat ablation; error examples.
6. **Limitations.** Synthetic sessions; Spider-scale DBs; English only; LLM-written utterances; the
   lexical restatement heuristic; generator-family bias.

## Numbers already in hand (v0, uniform definitions; v1 will replace them)
| | SParC | CoSQL | CoSQL (full) | MMSQL | **LoCoSQL v0** |
|---|---|---|---|---|---|
| turns / dialogue | 2.85 | 3.44 | 5.18 | 5.42 | **32.8** |
| context-dependent SQL turns | 47.0% | 32.3% | 34.1% | 29.2% | **69.7%** |
| dependencies ≥ 5 turns back | 0% | 1.4% | 1.5% | 1.1% | **17.6%** |
| dependencies ≥ 10 turns back | 0% | 0% | 0% | 0% | **2.1%** |
| max dependency distance | 3 | 7 | 9 | 6 | **48** |
| topic returns / dialogue | 0 | 0.03 | 0.03 | 0.06 | **1.03** |
| mean return distance | – | 2.1 | 2.5 | 2.8 | **13.5** |
| gold empty result | 4.7% | 1.8% | 2.5% | 3.3% | **62.4% (fixed in v1)** |
| JOIN % | 37.7 | 30.8 | 33.2 | 27.1 | **10.4 (v1 targets ~30)** |

(Inheritance is thread-scoped: an atom counts as inherited only if the thread's previous SQL turn holds it.)

The v1 generator's planner alone yields a mean return distance of about 14 turns, with 91% of returns
8 or more turns back (✅ measured on 300 planned sessions).

## Anticipated reviewer objections and our answers
| Objection | Answer |
|---|---|
| "Synthetic dialogues are unnatural" | Human naturalness ratings and validation (κ) ⏳; the turn structure is planned, the language is LLM-realized; we compare utterance length and ellipsis density with human-written CoSQL |
| "Gold SQL may be wrong" | Every turn executes and returns a non-empty result (v0 → v1: 62% → ~0% empty ⏳); human SQL correctness check on 300 turns ⏳ |
| "It's just longer CoSQL" | Table 1: dependency distance, returns, distractors and state labels are qualitatively different, not only longer |
| "Generator bias" | Two generator families; report EX by generator; exclude the same family from headline numbers ⏳ |
| "EnterpriseMem-Bench already does memory for T2SQL" | Its sessions are ~5 turns, 3 domains, with a turn-level flag only; we have 20–50 turns, ~110 DBs, atom-level state, returns and chitchat |
| "SCR is lexical" | It is deliberately simple and judge-free; we validate it against human judgments of summary completeness on a sample ⏳ and show it beats the LLM judge at predicting EX |

## Open questions to resolve
- Which second generator family (Anthropic or Gemini)?
- Do SParC/CoSQL get full model × strategy runs, or only `none`/`full` as reference points? (Leaning
  towards the latter, for budget.)
- Release v1 under the same HF repo (new config) or a new repo? (Leaning towards the same repo, config `v1`.)
