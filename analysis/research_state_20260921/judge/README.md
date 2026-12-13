# LLM-Judge extracted results

Generated from `long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20` without modifying the campaign.

## Audit

- Primary judgments: **2560/2560**
- Exact experimental cells: **128**
- Cell sizes: **{20: 128}**
- Validation errors: **0**
- Judge-repeat judgments: **0/246 expected by the 10% rule**
- Semantic judge-output warnings: **7**
- Legacy judgments without `attempt_status.json`: **20**

The primary evaluation is complete. Judge-repeat reliability is a separate
requirement and is incomplete when the final count above is below the expected
count. Semantic warnings are schema-valid but potentially inconsistent outputs
that should be reviewed before final statistical inference. The missing status
markers are from early successful calls and do not invalidate their judgment
and AGY provenance. All affected trajectory IDs are listed in `audit.json`.

## Files

- `trajectory_results.jsonl`: lossless analysis table, one joined trajectory per line.
- `trajectory_results.csv`: spreadsheet-compatible form, including full rationales.
- `cell_summary.csv`: one row per model/task/difficulty/condition/history cell.
- `failure_distribution.csv`: dominant-failure counts and rates per exact cell.
- `condition_vs_raw_paired_contrasts.csv`: within-problem PSR/SSR/SRVC minus RAW.
- `retain_vs_clear_paired_contrasts.csv`: within-problem Retain minus Clear injection.
- `judge_repeat_reliability.csv`: repeat agreement; empty statistics mean repeats are absent.
- `audit.json`: completeness, pairing, null-score, provenance, and repeat audit.
- `extraction_manifest.json`: row counts and SHA-256 hashes of derived files.

Contrast confidence intervals are paired normal approximations and are
descriptive. Final paper inference should use the predeclared paired or
hierarchical analysis rather than treating these intervals as the sole test.
