# LoCoSQL: Literature Survey

*Compiled 2026-12-14 for an ACL short-paper submission. Numbers marked † come from
abstracts or search snippets and must be checked against the PDF before they go in the paper.*

LoCoSQL sits where three research lines meet:

1. **Conversational / interactive Text-to-SQL**: context-dependent semantic parsing.
2. **Long-term conversational memory and summarization**: memory systems, context compression, "lost in conversation".
3. **Interactive data-analysis and tool-use agents**: long-horizon, stateful interaction.

None of these lines covers what LoCoSQL targets: **long (20–50 turn), cross-table, exploratory
SQL sessions with topic returns, long-range ellipsis, and chitchat distractors, with gold
*active-state* annotations per turn.**

---

## 1. Conversational and interactive Text-to-SQL

| Dataset | Year / venue | Size | Turns per dialogue | Source DBs | What it tests | Gap relative to LoCoSQL |
|---|---|---|---|---|---|---|
| **ATIS** (context-dependent) | Suhr et al., NAACL 2018 | ~1.6k interactions | ~7 | 1 (flights) | Context-dependent parsing | Single domain |
| **SParC** | Yu et al., ACL 2019 | 4,298 sequences, ~12k Qs | ~3 | 200 Spider DBs | Sequential question decomposition | Short, single thread, no chitchat |
| **CoSQL** | Yu et al., EMNLP 2019 | 3k+ dialogues, 10k+ SQL | **3.4** (measured: train 3.40, dev 3.44, max 10) | 200 Spider DBs | WoZ dialogue, clarification, system responses | Short; context dependency not annotated |
| **CHASE** | Guo et al., ACL 2021 | 5,459 sequences (zh) | ~3† | 280 DBs | Chinese context-dependent parsing | Chinese, short |
| **DIR** (rewrite annotations) | Auracion, 2022–23 | 5,908 dialogues | as SParC/CoSQL | Spider | Rewrites each turn into a self-contained question; parsing the gold rewrites gives +11.8 (SParC) / +27.2 (CoSQL) QEM† | Shows that ellipsis resolution is the bottleneck, but only within short dialogues |
| **PRACTIQ** | 2024/25 (arXiv 2410.11076) | — | short | Spider/BIRD | Ambiguous and unanswerable questions with clarification | Mostly single question + clarification |
| **MMSQL** | Guo et al., IJCNN 2025 (arXiv 2412.17867) | test set hand-annotated | ~5† | SParC/CoSQL DBs | Answerable / ambiguous / unanswerable / **improper (chitchat-like)** question types | Short; "improper" turns are the closest prior analogue to LoCoSQL chitchat |
| **BIRD-Interact** | Huo et al., ICLR 2026 (arXiv 2510.05318) | 600 tasks (300 lite), up to 11,796 interactions† | dynamic | BIRD-style + KB | Clarification, KB retrieval, error recovery with a user simulator; GPT-5 solves 8.67% (cc) / 17.0% (aa)† | Task-completion focus; does not isolate long-range memory or annotate state |
| **DySQL-Bench** | ACL Findings 2026 (arXiv 2510.26495) | 1,072 tasks (561 short / 501 long)† | dynamic | BIRD + Spider 2, 13 domains | Evolving intents, full CRUD, user simulator; GPT-4o 58.3% overall† | Intent evolution within one task; no topic returns or memory annotations |
| **TIDE-Bench** | EMNLP 2026 (arXiv 2608.29543) | 1,542 samples from 514 BIRD SQLs† | short | BIRD | Chain ambiguity and **intent drift** (retract/replace) | Drift inside one question chain, not across a long session |
| **EnterpriseMem-Bench** | Tummalapenta & Addanki, arXiv 2605.26394 (May 2026) | 300 sessions, 1,400 turns† | **≈4.7 (tiers up to 6–10)†** | BIRD financial, SEC EDGAR, Northwind | **Memory architectures** for multi-turn T2SQL: stateless EX drops to 0 by turn 3; a 2-turn window recovers to 75–86%† | **Closest competitor.** Sessions are short and from 3 enterprise domains; turn-level dependency flag only, no atom-level state, no chitchat, no topic returns |
| **MTSQL-R1** | ACL 2026 | — | "long-horizon"† | — | RL/agentic training for multi-turn T2SQL | A method, not a benchmark; possible baseline |
| **OCTOPUS** | OpenReview (2025/26) | 10,874 dialogues† | ? | 74 DBs† | Synthetic multi-turn T2SQL | Check its turn length before claiming novelty |
| **Spider 2.0 / BIRD** | 2024 / 2023 | — | single-turn | enterprise / large DBs | Hard single-turn SQL | Not conversational |

**Methods on context-dependent T2SQL to cite or use as baselines:** EditSQL (Zhang et al. 2019), IGSQL,
R²SQL, RAT-SQL+TC, PICARD, **CQR-SQL** (question reformulation, arXiv 2205.07686), **DELTA**
(rewrite then parse), TP-Link (utterance linking for coreference), Track-SQL (arXiv 2603.05996: schema
and context tracking), ACT-SQL / CoE-SQL (LLM chain-of-editions), MEM-SQL (arXiv 2611.18338).

**What this means for LoCoSQL**
- Prior conversational T2SQL datasets average **about 3–5 turns**. LoCoSQL is **about 10× longer** (mean
  32.8, max 50), and ~2% of context dependencies reach back 10 or more turns (max 49).
- The newer interactive benchmarks (BIRD-Interact, DySQL, TIDE) study *interaction* (clarification,
  drift, CRUD), not *long-horizon state retention*. EnterpriseMem-Bench studies memory but with
  short sessions. LoCoSQL can claim the **long-session, multi-thread, state-annotated** niche.
- DIR's rewrite gains show that **ellipsis resolution is the main bottleneck**. LoCoSQL's 47%
  elliptical-turn rate, at long range, extends that bottleneck to the regime where memory matters.

---

## 2. Long-term conversational memory and summarization

| Benchmark / system | Year | What it measures | Relation to LoCoSQL |
|---|---|---|---|
| **MSC** (Multi-Session Chat) | Xu et al., ACL 2022 | Persona consistency across sessions | Open-domain chat; no executable ground truth |
| **Recursive summarization (RSum)** | Wang et al., arXiv 2308.15022 | Recursive summaries as dialogue memory, evaluated on MSC consistency | **Baseline**; its evaluation does not check whether *constraints* survive compression |
| **MemoryBank** | Zhong et al., AAAI 2024 | Ebbinghaus-decay memory | Baseline (the archived pilot suggested decay is a poor fit for analytical constraints) |
| **MemGPT / Letta** | Packer et al., 2023 | OS-style paged memory | Baseline family |
| **LoCoMo** | Maharana et al., ACL 2024 | QA over very long multi-session dialogues | Name proximity (cite and distinguish); QA, not executable state |
| **LongMemEval** | Wu et al., ICLR 2025 | 5 abilities: extraction, multi-session reasoning, temporal, knowledge update, abstention | **Knowledge update** and **abstention** have counterparts in LoCoSQL (filter override; chitchat → no SQL) |
| **Mem0** | Chhikara et al., 2025 | Production memory layer | Baseline; in the archived pilot, paraphrase-style memories lost SQL constraints |
| **A-MEM**, **Zep** | 2025 | Agentic / temporal-KG memory | Optional baselines |
| **MemoryAgentBench** | ICLR 2026 | Accurate retrieval, test-time learning, long-range understanding, **selective forgetting** | Selective forgetting corresponds to LoCoSQL context resets on topic switch |
| **BEAM** | 2025/26 | 100K–10M-token memory recall† | Scale-oriented; not task-grounded |
| **"Memory Matters, but Retrieval Is Not Enough"** | arXiv 2611.35997 | Conversational-memory scores **do not transfer** to agentic settings where memory must drive actions† | **Key motivation:** LoCoSQL scores memory by *executable downstream actions* |
| **LLMs Get Lost in Multi-Turn Conversation** | Laban et al., ICLR 2026 (arXiv 2505.06120) | Sharded instructions give a 39% average drop from single- to multi-turn across 6 tasks (including SQL) | **Central citation**: the effect is shown on short sharded tasks; LoCoSQL tests it at 20–50 turns with natural thread switching |
| **Intent Mismatch …** | arXiv 2602.07338 | Mediator rewrites vague inputs → mitigates the drop | Rewrite-style baseline (as CQR-SQL / DIR) |
| **Context Rot** (Chroma, 2025), **NoLiMa** (ICML 2025), **Lost in the Middle** (TACL 2024), RULER | — | Degradation with length and **distractors** | Motivates chitchat as distractors; LoCoSQL measures this inside a task |
| **LoCoEval** | arXiv 2603.06358 | Long-horizon conversational context management (code repositories) | Parallel idea in a different domain; name is close, so cite and distinguish |
| **ReMEMBER** (streaming summarization) | arXiv 2608.09043 | Memory should recover the *evidence the current window presupposes* | Same thesis as `required_context`; LoCoSQL provides gold labels for it |

**Context compression for agents:** ACON (arXiv 2510.00615: generic summaries drop details needed
later), observation masking vs. summarization (JetBrains, arXiv 2508.21433), CompAct-Bench
(arXiv 2611.25673: working-context compaction), GACC-Bench (arXiv 2610.21893), the agent context
compression survey (UCSD, 2026: "in-compression information loss" should not be judged by end-task
success alone), LLMLingua (2023).

**What this means for LoCoSQL**
- Memory benchmarks score **free-text QA with LLM judges**. LoCoSQL scores memory **by execution** and
  by **exact atom-level state recall**, with no judge involved. That is a cleaner signal of
  *constraint-preserving* summarization.
- The compression literature names "information loss" as an open evaluation problem.
  `required_context` gives **gold labels of what a summary must preserve at each turn**.

---

## 3. Interactive data-analysis and tool-use agents

| Benchmark | Year | Relevance |
|---|---|---|
| **Tapilot-Crossing** | Li et al., 2024 (arXiv 2403.05307) | 1,024 interactive data-analysis interactions in pandas, with private/action scenarios; closest in spirit (analyst sessions), but a single user input per step† and no SQL state labels |
| **IDA-Bench**, **ConDABench** | 2025 | Interactive guided / conversational data analysis |
| **DA-Code**, **DSBench**, **InfiAgent-DABench**, **DABstep** | 2024–25 | Data-science agent tasks; single-task, not conversational memory |
| **τ-bench / τ²-bench** | Sierra, ICLR 2025 | Tool-agent-user conversations over DB APIs and policies |
| **BFCL v3 multi-turn (Long Context split)** | 2024–25 | Keep state across user turns in function calling |
| **"You don't need long context"** | arXiv 2611.05306 | Context management on τ²/BFCL/Terminal-Bench |
| **APIGen-MT** | arXiv 2504.03601 | Synthetic multi-turn tool data via simulated agent-human interplay; a methodological precedent for LoCoSQL-as-generator |

**What this means for LoCoSQL:** tool-use benchmarks test long-horizon state with *API state*.
LoCoSQL contributes the **analytical-query** version, where state is a set of compositional
constraints (filters, groupings, aggregates) that users reference elliptically. This is a
linguistic problem as well as a bookkeeping one.

---

## 4. Synthetic data generation for Text-to-SQL

OmniSQL / SynSQL-2.5M (2025), SQL-Factory, Spider-Syn/Spider-Realistic (robustness), QDA-SQL (MMSQL's
generator). The usual reviewer concerns: **naturalness**, **value grounding**, **LLM self-preference
when the generator family is also evaluated**, and **human validation**. Every one of these needs an
answer in the paper (see `paper_plan.md`).

---

## 5. Positioning

> Existing conversational Text-to-SQL benchmarks run about 3–5 turns and follow a single question
> thread. Memory benchmarks score free-text answers with LLM judges. LoCoSQL is the first
> benchmark of **long (20–50 turn) exploratory analyst sessions**: users interleave several tables,
> return to earlier threads, refer back elliptically across long distances, and mix in chitchat.
> Every turn carries **gold active-state annotations**, so failures can be attributed to memory
> (*what was lost*), to resolution (*what was misread*), or to generation.

**NLP contributions to emphasize (ACL track: Resources & Evaluation, or Dialogue):**
1. **Discourse phenomena at long range**: ellipsis and anaphora whose antecedent is many turns back,
   **topic shift and topic return** (discourse structure), and distractor turns.
2. **Atom-level state as a reference for summarization faithfulness**: a reference-based,
   judge-free metric for "did the summary keep the constraints?"
3. **Executable grounding of memory evaluation**: links memory quality to the correctness of
   downstream actions, which conversational-memory QA benchmarks do not measure.
4. **A controllable generator**: length, number of tables, ellipsis density and distractor ratio
   are dials for stress-testing.

---

## 6. Still to verify before writing related work

- [ ] Download EnterpriseMem-Bench, OCTOPUS, MTSQL-R1 and DySQL-long. Get their exact turns per dialogue and check for topic returns.
- [ ] MMSQL turn statistics and the proportion of "improper" turns (the chitchat analogue).
- [ ] CHASE turns per dialogue (check the paper).
- [ ] Confirm all † numbers from the PDFs.
- [ ] Search ACL/EMNLP 2026 proceedings and arXiv (Oct–Dec 2026) once more for any "long conversational text-to-SQL" benchmark.
