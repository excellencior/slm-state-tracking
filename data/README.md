# Data

| Folder or file | Contents |
|---|---|
| `raw/` | 544 compressed `results_final.json.gz` files with all 96,000 primary episodes (conversations, reasoning, per-episode metrics) |
| `judgments/` | 9,600 primary judge decisions |
| `judge_inputs/` | exactly what the judge saw for each decision (blinded package) |
| `judgment_repeats/` | 1,089 second judgments, one folder per campaign: 960 repeat the primary judgments used for reliability, 128 repeat excluded-protocol episodes (memory_v2 campaign), and one primary repeat (`298c882fab844e4d5172cc9a`) is kept but not counted. The seeded memory_v2 draw gave 129 primary and 127 excluded items; to balance them, the last primary item drawn was left out and the next excluded item in the draw order was added |
| `excluded_prior_memory_protocol/` | 12,800 memory episodes excluded from the primary results (contradictory history instruction) |
| `inventory/` | episode and judgment indexes, validation counts, and `release_postprocessing.json` |
| `summaries/` | derived tables; every table has a `paper_configuration` column where it applies |
| `*_release_manifest.csv` | original source path, release path, and SHA-256 digest of each released file |
| `ORIGINAL_DATA_GUIDE.md` | description of the original workspace layout |

## Labels used in the files

The external-state runs were organized in two sources that pair the tasks differently from the paper's configurations A and B. Older condition names also appear in some files.

| Data label | Where | Paper name | Note |
|---|---|---|---|
| `external_A / bfs` | data/raw/external_A/*/bfs | Configuration A (BFS) | current node and visited set; no queue |
| `external_A / dfs` | data/raw/external_A/*/dfs | Configuration B (DFS) | stack supplied |
| `external_B / bfs` | data/raw/external_B/*/bfs | Configuration B (BFS) | queue supplied |
| `external_B / dfs` | data/raw/external_B/*/dfs | Configuration A (DFS) | current node and visited set; no stack |
| `RAW, raw, raw_anchor` | condition | RAW | no reminder; raw_anchor is the control-arm label |
| `PSR, recency_repeat, prose_state_reminder_psr` | condition | PSR | prose state reminder |
| `SSR, registry, structured_state_reminder_ssr` | condition | SSR | structured state reminder |
| `VI, vi, SRVC, state_report_verification_and_correction_srvc` | condition | VI | verifiable injection (state report + delayed correction) |
| `Oracle, oracle_anchor` | condition | Oracle | queue or stack supplied every turn |
| `Free, free_history, free_memory_only` | condition | Free memory | model-chosen JSON fields |
| `Fixed, fixed_history, fixed_memory_only` | condition | Fixed memory | prescribed JSON fields |
| `Unconstrained, model_memory_injection, model_memory_only` | condition | Unconstrained memory | no decoder-constrained envelope |
| `retain` | history_policy | retain / retained history |  |
| `clear_injection` | history_policy | clear | external state only |
| `memory_only` | history_policy | memory only | model memory only |
| `no_history` | history_policy | no history | RAW/Oracle controls only |
| `controls_feedback_only` | component | feedback-only retries |  |
| `controls_current_observation` | component | observation-repeated retries |  |
| `acc / aqa_prefix` | metric | correct-prefix score P (AQA-Bench ACC) |  |
| `min_decov` | metric | AQA-Bench goal metric G_min = 1 - coverage |  |
| `sum_decov` | metric | AQA-Bench policy metric G_sum | sum of G_min over steps |
| `aqa_success` | metric | algorithm-correct completion S | completion and ACC = 1 |

## Summary tables added for the paper

- `aqa_native_metrics_by_cell.csv`, `aqa_native_metrics_by_task_arm.csv`: AQA-Bench ACC, G_min, G_sum, coverage, valid-move rate, completion.
- `judge_campaigns.csv`: the five judge campaigns, the components each covers, and repeat counts.
- `judge_repeat_reliability.csv`: exact agreement, mean absolute difference, and quadratic weighted kappa for repeat judgments.
- `judge_vs_executable_agreement.csv`: Spearman correlations between judge ratings and executable outcomes.
- `condition_crosswalk.csv`: the table above.
