> This guide describes the original workspace. In this release, `data/raw/` contains portable `.json.gz` files, `data/judgments/` contains regular files, and `raw_release_manifest.csv` maps original source paths to release paths.

# Research data

This is the study's organized access point. Original experiment files stay
in their existing locations. The `raw/` and `judgments/` trees use relative
symbolic links, so browsing does not create a second copy of the large data.

## Start here

| Need | Location |
| --- | --- |
| Browse raw conversations | `raw/<family>/<model>/<task>/<difficulty>/<condition>/<history>/.../results_final.json` |
| Browse primary judge decisions | `judgments/<family>/<model>/<task>/<difficulty>/<condition>/<history>/case_*.json` |
| Find any selected episode and its raw array position | `inventory/episodes.csv.gz` |
| Find its judge scores, comments, and decision file | `inventory/primary_judgments.csv.gz` |
| Review all 480 experimental cells | `summaries/outcomes_by_cell.csv` and `summaries/judges_by_cell.csv` |
| Compare task/condition/history groups | `summaries/outcomes_by_task_arm.csv` and `summaries/judges_by_task_arm.csv` |
| Compare checkpoints | `summaries/outcomes_by_model_task_arm.csv` |
| Inspect judge consistency warnings | `summaries/semantic_warning_judgments.csv` |
| Compare primary and warning-free rating means | `summaries/judge_warning_sensitivity.csv` |
| Locate files outside the primary scope | `inventory/files.csv.gz` |
| Check validation and scope | `inventory/validation.json` |
| Review source hashes | `inventory/raw_sources.csv` |

The source-directory suffix records minimum/maximum selected case IDs and
a hash prefix. Case IDs inside a source are not necessarily contiguous.
Use the episode index for exact membership.

## Primary scope

| Family | Episodes | Primary judgments | Histories / variants |
| --- | ---: | ---: | --- |
| External state A | 25,600 | 2,560 | RAW, PSR, SSR, VI; retain / clear old injections |
| External state B | 25,600 | 2,560 | Same factors, with changed queue/stack supply |
| Unconstrained memory | 6,400 | 640 | Retained dialogue / memory only |
| Free/fixed memory | 12,800 | 1,280 | Free/fixed fields × retained dialogue / memory only |
| Feedback-only controls | 12,800 | 1,280 | RAW/oracle × retained dialogue / no dialogue |
| Observation-repeated controls | 12,800 | 1,280 | Same factors, with current adjacency on retries |
| **Total** | **96,000** | **9,600** | **480 cells; 200 episodes and 20 judgments per cell** |

There are 800 matched graph instances. The judge sample reuses 80 of those
instances across the 120 checkpoint–arm combinations; the 9,600 judgments
are not independent graph samples. An episode is a complete interaction,
not a request, retry, model-memory update, or judge repetition. Primary
judgments map one-to-one to selected episode IDs. Additional judgment
attempts and repeats remain in the file inventory and are not counted as
new primary cases. The 12,800 episodes with superseded memory instructions
are indexed separately for protocol-sensitivity analysis and excluded from
the primary total. Partial campaigns, mirrors, interrupted attempts, and
transfer backups have explicit inventory roles.

## Data dictionary and conventions

- `component`: experimental family in the scope table.
- `model`, `task`, `difficulty`, `condition`, `history_policy`: cell factors;
  model aliases and frozen condition names are normalized for comparison.
- `case`: original dataset index, paired only within task and difficulty.
- `graph`: SHA-256 of sorted node/edge data; confirms structural matching.
- `episode_id`: stable hash of family, cell factors, and case; an audit key
  used in data files, not an identifier printed in the manuscript.
- `completion`: all graph nodes reached (binary).
- `aqa_prefix`: uninterrupted algorithm-correct initial sequence divided by
  the recorded answer-sequence length. A retained terminal failure marker
  is included in that denominator.
- `aqa_success`: completion plus a perfect AQA prefix (binary).
- `strict_fifo_success`: sorted-neighbor FIFO completion for BFS; the same
  as AQA success for DFS. These targets are not interchangeable for BFS.
- `format_failures`, `invalid_action_attempts`, `context_exhaustions`,
  `rounds`: per-episode recorded counts.
- `source`, `trajectory_index`: original physical JSON and zero-based index
  into its `single_results` array. `declared_source` preserves the earlier
  source path; `organized_source` points to the browsing view.
- `source_sha256`: hash of the original result file. The 544 canonical raw
  sources were checked against existing frozen source manifests.
- Judge dimensions: ordinal 1–5 ratings of state tracking, algorithm/action
  coherence, history/feedback use, and visible response quality. The judge
  input includes captured reasoning when available, visible responses,
  observations, and reference state. Captured reasoning is not replayed as
  visible conversation history.
- `judge_source`, `judge_sha256`: validated primary judgment and its hash.
  Other attempts with the same case are not independent samples.
- `n` in summaries: episodes for outcome summaries; judgments for judge
  summaries. Outcome fractions are stored on 0–1 scales; paper percentages
  multiply by 100. Judge ratings retain their original 1–5 scale.

`files.csv.gz` catalogues all files under the experiment, dataset, and
analysis roots. Content hashes are populated for every final result file
and primary judgment. Byte-identical mirrors are distinguished from other
historical results; excluded memory-source hashes also match their frozen
audit. Other supporting files have metadata and
role labels; an empty hash is not a claim of checksum verification.

## Rebuild and portability

From the repository root:

```bash
python3 analysis/organize_research_data.py --verify-raw
```

The organizer verifies every selected graph, stored endpoint, source hash,
and the BFS/DFS prefix through offline replay. It never runs a model or
changes original records. It refuses to overwrite ordinary files in the
browsing trees. Move the repository as a whole to preserve relative links;
when transferring just this view, include the original sources or use the
episode/source inventories to reconstruct it.
