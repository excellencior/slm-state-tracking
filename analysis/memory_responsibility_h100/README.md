# H100 memory-responsibility analysis

Source: `latest_run/memory_responsibility_h100` (the backed-up H100 run). The
planned population is 25,600 trajectories: 4 models × 2 tasks × 2 difficulty
levels × 8 arms × 200 paired problems. The arms are retained/no-history RAW,
retained/no-history oracle, free-form memory with retained history, free-form
memory only, fixed-schema memory with retained history, and fixed-schema memory
only. Verify this inventory against resolved manifests and final results before
reporting any outcome.

The primary objective result is strict traversal success (`failure_none`) on
all 200 paired problems per cell. Also report completion, traversal correctness,
format failures, invalid actions, context exhaustion, and rounds; do not treat
completion alone as correct traversal. Report each model/task/difficulty/arm
with its history policy, then paired within-problem differences. Core contrasts:

1. Oracle versus RAW at the same history policy: value of externally supplied
   state.
2. Free versus fixed memory at the same history policy: effect of allowing the
   model to choose its own memory schema.
3. Memory only versus no-history RAW and oracle: whether model-maintained state
   helps when earlier turns are absent.
4. Retained-history versus memory-only within each schema: effect of delivered
   conversation history, with the prompt caveat below.

Run `python3 -m analysis.memory_responsibility_h100.objective` from the study
root to re-audit the complete population and regenerate
`objective_cells.csv` and `objective_paired_contrasts.csv` without model calls.
The contrast CSV reports treatment minus reference for matched problem IDs;
descriptive means are not uncertainty intervals or causal estimates.

For memory mechanisms, measure memory update acceptance, rejected updates,
memory-token use, and changes in top-level key sets across turns. A key-set
change in free-form memory is a descriptive behavior, not automatically an
error; inspect saved traces before calling it a failure. Examine whether these
behaviors and task success vary by model, without attributing differences solely
to parameter count.

The LLM judge uses the existing frozen rubric, model, prompt, blinded packages,
seed `20260915`, 20 shared cases plus 20 reserves per task/difficulty, and a
10% repeat pass. This produces 2,560 primary judgments across 128 cells. Run
`./setup/run-memory-v2-judge` after the previous combined-followup judge has
finished; the launcher resumes saved judgments, uses three concurrent calls,
and writes extracted tables under
`long_horizon_results/llm_judge/analysis/memory_v2_paired_seed_20260915_n20`.

Interpretation caveat: the `free_history` and `fixed_history` saved prompts say
“Earlier conversation turns are not provided,” while their resolved history
policy is `retain`. Saved request histories show earlier turns were delivered
(`context_history_turns` increases), whereas the memory-only arms show zero.
The contrast therefore compares delivered context under mismatched wording; it
is not a clean prompt-matched test of history availability. Keep this caveat
beside every history-effect claim and do not silently change the completed run.
