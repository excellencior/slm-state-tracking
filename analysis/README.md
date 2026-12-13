# Experiment analysis

This directory contains derived reports built from the validated trajectories
under `long_horizon_results/`. It is separate from the executable experiment
stack in `setup/`.

Start with the [21 September 2026 consolidated research review](research_state_20260921/RESEARCH_STATE.md).
It covers all 25,600 trajectories and 2,560 primary judgments, includes paired
uncertainty and trace review, and documents a temporal ambiguity in the recorded
SRVC corrections. Its [task list](research_state_20260921/TASKS.md) separates the
completed review from remaining evaluator validation and paper decisions.

| Report | Purpose |
|---|---|
| [`CELL_PERFORMANCE_RESULTS.md`](CELL_PERFORMANCE_RESULTS.md) | Historical three-model, 96-cell objective report; use the consolidated review for current four-model coverage |
| [`TOKEN_BUDGET_CONTEXT_ANALYSIS.md`](TOKEN_BUDGET_CONTEXT_ANALYSIS.md) | Historical three-model token/context report; fresh four-model counts are in the consolidated review |
| [`LLM_AS_JUDGE_METRICS.md`](LLM_AS_JUDGE_METRICS.md) | Evidence-anchored turn- and trajectory-level reasoning rubric, derived metrics, and judge-validation protocol |

The reports are derived research artifacts. The underlying
`results_final.json` trajectories remain the authoritative evidence.
