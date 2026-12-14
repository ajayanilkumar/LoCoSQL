# Tables, charts and diagrams for the paper

*ACL short paper: 4 pages of main text, so at most ~2 tables and ~2–3 figures in the body; everything
else goes in the appendix. "Source" is the script or results file that produces each item.*

## Main body

| # | Type | Content | Source | Status |
|---|---|---|---|---|
| **Fig. 1** | Diagram | An annotated LoCoSQL session excerpt: color-coded threads, a chitchat turn, an elliptical turn, a topic return with an arrow to its origin turn and the dependency distance, and a system failure showing a **stale filter** | Hand-drawn (TikZ / draw.io) from a real v1 conversation | ⏳ needs v1 |
| **Table 1** | Table | Dataset comparison: dialogues, turns/dialogue, context-dependent %, dependency distance (mean / ≥5 / ≥10 / max), returns per dialogue, return distance, distractor %, ellipsis %, JOIN %, gold empty %, executable? state labels? | `locosql.analysis.dataset_metrics` (+ `analysis.ellipsis`) → `results/tables/dataset_comparison.md` | ✅ v0 / ⏳ v1, ellipsis column |
| **Table 2** | Table | Main results, models × strategies: EX, EX on context-dependent turns, EX on returns, EX elliptical vs. explicit, stale-filter rate, state F1, tokens per turn. Oracle row = memory upper bound | `locosql.eval.cli report` → `results/tables/main_results.md` | ⏳ |
| **Fig. 2** | Chart (2 panels) | (a) EX vs. turn position (buckets 1–10 … 41–50), one line per strategy; (b) EX vs. dependency distance (0, 1, 2–4, 5–9, 10+) | `EX_by_position`, `EX_by_distance` in `eval_summary.json` → `scripts/make_figures.py` | ⏳ |
| **Fig. 3** | Chart | Summary constraint recall vs. EX: EX rate by SCR bin, with AUC / point-biserial r for SCR vs. the LLM-judge score shown in the legend or an inset bar | rsum runs with `--judge-rate` | ⏳ |

## Appendix

| # | Type | Content | Source | Status |
|---|---|---|---|---|
| A-Fig. 1 | Diagram | Generation pipeline: DB + values → session plan (threads, returns, chitchat, edits) → chunked LLM realization → validation (parse / execute / non-empty / thread tables / return restores state) → repair or regenerate → deterministic state annotation | Hand-drawn | ⏳ |
| A-Tab. 1 | Table | Data quality v0 → v1: executes %, empty gold %, hallucinated literals %, repairs per conversation, JOIN %, GROUP % | `scripts/validate_execution.py`, generator meta | ✅ v0 / ⏳ v1 |
| A-Tab. 2 | Table | Human validation: SQL correct %, required-context precision/recall, ellipsis label agreement, naturalness (1–5), Cohen's κ | Annotation sheet (to export) | ⏳ |
| A-Tab. 3 | Table | v1 composition: turn types (new_thread / refine / override / drop / return / chitchat), length distribution, DBs, dev/test split | v1 stats | ⏳ |
| A-Fig. 2 | Chart | CCDF of dependency distance per dataset (log-log): LoCoSQL's long tail vs. the others | `scripts/make_figures.py --only distance` | ✅ v0 / ⏳ v1 |
| A-Tab. 4 | Table | Ellipsis density per dataset (one LLM classifier) + classifier accuracy against LoCoSQL / human labels | `locosql.analysis.ellipsis` | ⏳ |
| A-Tab. 5 | Table | EX by turn type (refine / override / drop / return) per strategy; overrides and drops expose stale state | `EX_by_turn_type` | ⏳ |
| A-Fig. 3 | Chart | Stale-filter rate by strategy, split into all turns vs. turns after a switch or return | `stale_filter_rate*` | ⏳ |
| A-Tab. 6 | Table | Chitchat ablation: EX with vs. without distractor turns in the history (2 strategies) | rerun with chitchat filtered from history | ⏳ |
| A-Fig. 4 | Chart | Controllable difficulty: EX vs. a generator setting (length 20→50, chitchat 0→20%), fixed model and strategy | small generated slices | ⏳ (if time) |
| A-Tab. 7 | Table | Reference points: the same harness on SParC / CoSQL / MMSQL with `none` and `full` (shows LoCoSQL is harder because of context, not SQL) | eval CLI on `sparc_dev`, `cosql_dev`, `mmsql_test` | ⏳ |
| A-Tab. 8 | Table | Qualitative error examples: stale filter, lost filter, wrong thread on return, SQL on a chitchat turn | hand-picked from runs | ⏳ |
| A-Sec. | Text | Prompts (generation, repair, parser, summary, rewrite, judge), session-plan settings, datasheet / dataset card, license, compute and cost | repo | ✅ prompts exist |

## Style notes
- One consistent color per strategy across Fig. 2, Fig. 3 and A-Fig. 3; use the same strategy order in
  every table.
- Report numbers as percentages with one decimal; bold the best non-oracle value per column.
- Every chart caption states n (turns) and the model.
