# Hypothesis Convergence Plan

## Status and interpretation boundary

The 2,560 primary LLM-Judge evaluations are complete and cover 128 exact
experimental cells with 20 paired problems per cell. The patterns below were
identified after examining these results. They are therefore
**data-derived hypotheses**, not preregistered confirmatory hypotheses.

The current sample can support transparent exploratory conclusions. For a
strict confirmatory claim, freeze the hypotheses and analysis now, then test
them on unused data. The frozen reserve contains 20 unused problem IDs in each
task/difficulty stratum. The complete 25,600-trajectory deterministic dataset
can independently test objective outcomes, while a newly judged reserve is
needed to confirm reasoning-quality outcomes.

## What the current data says

The values below are balanced descriptive means or within-problem mean
differences from the extracted analysis tables. They are not significance
tests.

| Comparison | Judge-score difference | Completion difference | Traversal-correctness difference |
|---|---:|---:|---:|
| PSR minus RAW | +1.034 | +0.344 | +0.167 |
| SSR minus RAW | +1.216 | +0.361 | +0.229 |
| SRVC minus RAW | +0.769 | +0.319 | +0.202 |
| SSR minus PSR | +0.182 | +0.017 | +0.062 |
| SRVC minus SSR | -0.447 | -0.042 | -0.027 |

History retention has a condition-dependent effect:

| Condition | Retain minus Clear: judge score | Retain minus Clear: completion |
|---|---:|---:|
| RAW | +0.023 | +0.016 |
| PSR | +0.165 | +0.153 |
| SSR | +0.217 | +0.163 |
| SRVC | -0.030 | +0.016 |

Additional mechanism evidence:

- RAW is dominated by state loss: 60.6% of judged RAW trajectories.
- SSR has the highest no-dominant-failure rate: 30.8%.
- SRVC shifts toward mixed failures: 47.8%, suggesting that verification and
  response-format demands introduce interacting failure modes rather than
  simply removing state loss.
- The blinded judge composite correlates strongly with deterministic traversal
  correctness (`r = 0.813`). Algorithmic reasoning/action coherence has the
  strongest individual correlation (`r = 0.857`).
- Completed trajectories average 3.824 on the judge composite; incomplete
  trajectories average 1.712.
- BFS remains much weaker than DFS, including under state support. This makes
  task structure a necessary moderator rather than a nuisance variable.

## Proposed hypothesis set

### H1: External state support improves long-horizon state maintenance

Compared with RAW, PSR, SSR, and SRVC will improve state-tracking quality,
algorithmic reasoning/action coherence, and deterministic traversal
correctness.

Primary comparisons: each intervention versus RAW, paired by problem ID.

Primary outcomes: state-tracking quality and traversal correctness.

### H2: Structured reminders are more effective than prose reminders

SSR will outperform PSR on algorithmic reasoning/action coherence and
traversal correctness because the explicit state representation is easier to
recover and use consistently across turns.

Primary comparison: SSR versus PSR, paired by problem ID.

Primary outcomes: algorithmic reasoning/action coherence and traversal
correctness. Completion is secondary because its observed difference is small.

### H3: The value of retained injection history depends on the state-support mechanism

Retaining injected history will improve PSR and SSR more than RAW or SRVC.
Accumulated prose or structured reminders can reinforce state across turns,
whereas RAW has no injected state to retain and SRVC already supplies current
state plus corrective feedback.

Primary test: the interaction between state-support condition and history
policy, followed by paired Retain-minus-Clear comparisons within each
condition.

Primary outcomes: state-tracking quality, history/feedback use, and completion.

### H4: Verification imposes a cost and is not monotonically beneficial

SRVC will not consistently outperform SSR. Requiring state reports and
correction handling can offset the benefit of verification through additional
format, attention, and instruction-following demands.

Primary comparison: SRVC versus SSR, paired by problem ID.

Primary outcomes: visible-response quality, algorithmic reasoning/action
coherence, traversal correctness, and mixed-failure frequency.

This is a theoretically important negative hypothesis: more external control
does not necessarily produce better long-horizon reasoning in small models.

### H5: Intervention effectiveness is moderated by task and model

State support will have different effects in BFS and DFS and across model
families. In particular, BFS queue maintenance appears to remain a bottleneck
even when current state is injected. Model comparisons must therefore be
reported as model-specific effects rather than a simple parameter-count trend.

Primary test: condition-by-task and condition-by-model interactions.

This is a secondary hypothesis because the study was not designed to isolate
parameter count from architecture, training, or model family.

### H6: Process scores provide convergent evidence for objective behavior

Blinded state-tracking and algorithmic-coherence scores will positively track
deterministic traversal correctness and completion. This tests whether the
judge captures meaningful reasoning quality rather than surface style alone.

Primary outcomes: association with traversal correctness and separation of
completed from incomplete trajectories. This is convergent validity, not proof
that the judge is correct.

## Analysis hierarchy

Keep the paper focused by using three levels.

1. **Primary behavioral results:** completion and traversal correctness from
   all deterministic trajectories.
2. **Mechanism results:** the four LLM-Judge scores, first failure turn, and
   dominant failure mode from the paired sample.
3. **Robustness checks:** task, difficulty, model, history interaction,
   judge-repeat reliability, and manual validation.

Do not treat every available column as a separate hypothesis. Token counts,
rounds, detailed failure flags, rationales, and evidence turns are diagnostic
or supporting variables unless a specific claim requires them.

## Immediate sequence

1. Manually review the seven semantically inconsistent judgments listed in
   `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/audit.json`.
2. Complete or explicitly waive the 246-trajectory repeat pass. Without it,
   judge repeatability remains unmeasured.
3. Freeze H1--H4 as primary and H5--H6 as secondary/exploratory.
4. Fit one joint analysis per primary outcome using condition, history, task,
   difficulty, and model while preserving problem-ID pairing. Do not run a
   separate uncorrected test for every cell.
5. Report effect sizes and uncertainty first. Use multiplicity correction for
   the limited planned contrasts: intervention versus RAW, SSR versus PSR, and
   SRVC versus SSR.
6. Confirm objective-outcome hypotheses on the full deterministic dataset.
7. If strong confirmatory process claims are required, judge the frozen reserve
   only after this document and the analysis code are frozen.
8. Use rationales qualitatively: select representative, contradictory, and
   failure-transition cases using explicit rules rather than choosing examples
   that merely support the preferred story.

## Paper-level central claim

The current evidence supports a focused paper narrative:

> Small language models in long-horizon interactive traversal primarily fail
> through loss of task state. External state reminders substantially improve
> both reasoning quality and behavior, but their effectiveness depends on
> representation and history management. Structured reminders provide the most
> consistent benefit, while adding explicit state-report verification can
> introduce enough interaction and response burden to offset its corrective
> value.

This wording should remain provisional until the planned reliability,
validation, and confirmatory analyses are completed.

## Reproducible sources

- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/trajectory_results.jsonl`
- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/cell_summary.csv`
- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/condition_vs_raw_paired_contrasts.csv`
- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/retain_vs_clear_paired_contrasts.csv`
- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/failure_distribution.csv`
- `long_horizon_results/llm_judge/analysis/paired_seed_20260915_n20/audit.json`
