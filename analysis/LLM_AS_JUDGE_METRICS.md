# LLM-as-a-Judge Evaluation for Long-Horizon Trajectories

## Research purpose

The judge is used to determine **how state-support conditions and injection
history affect the model's reasoning across a multi-turn trajectory**. It does
not replace exact graph-based evaluation.

The four judged metrics are intentionally limited to the research question.

## Judged metrics

### 1. State-tracking quality

Whether the model maintains a correct belief about the current node, visited
nodes, frontier, BFS queue, or DFS stack as the interaction progresses.

This is the primary measure of long-horizon state maintenance.

### 2. Algorithmic reasoning and action coherence

Whether the reasoning follows the required BFS or DFS procedure and whether
the selected next node follows from that reasoning.

This distinguishes a correct action supported by coherent reasoning from a
lucky answer, and distinguishes a reasoning failure from an output-selection
failure.

### 3. History and feedback use

Whether the model uses relevant earlier observations, retained assistant
responses, state reminders, invalid-action feedback, and corrective feedback
appropriately. It also measures whether an error is corrected or persists into
later turns.

This is the primary measure for the retain-versus-clear comparison and for
studying correction uptake under SRVC.

### 4. Visible-response quality

Whether the visible model response is faithful to its reasoning, follows the
single-turn output instruction, and contains useful rather than misleading or
unnecessarily repetitive content.

Verbosity is not inherently good or bad. Extra visible reasoning is valuable
only when it helps preserve correct state or supports later in-context
reasoning.

## Common 1--5 scale

| Score | Meaning |
|---:|---|
| 1 | Fundamentally wrong or harmful across much of the trajectory |
| 2 | Major, repeated, or persistent problems |
| 3 | Mixed quality: useful reasoning alongside meaningful errors |
| 4 | Generally correct with isolated minor weaknesses |
| 5 | Consistently correct, coherent, and useful throughout |

If a dimension genuinely cannot be observed, the judge returns `null` rather
than inventing a neutral score.

## Additional judge outputs

The judge identifies:

- the dominant qualitative failure mode;
- the first turn where a consequential reasoning failure appears;
- the small set of turns supporting the judgment;
- a short evidence-grounded rationale; and
- confidence, used only to route uncertain cases for review.

The dominant failure labels are:

- `none`
- `state_loss`
- `algorithm_deviation`
- `history_misuse`
- `feedback_ignored`
- `response_quality_failure`
- `mixed`

## Metrics kept outside the LLM judge

These remain deterministic because the environment can measure them exactly:

- trajectory completion;
- traversal correctness;
- valid-move rate;
- invalid actions and format failures;
- rounds and recovery after invalid actions;
- SRVC report status;
- token usage, completion-cap contact, and context occupancy.

The paper should join these objective outcomes with the four judged process
metrics only after judging is complete.

## Evaluation procedure

1. Select problem IDs with the frozen paired, stratified sampling design below.
2. Judge one complete trajectory at a time.
3. Hide model identity, state-condition label, history-policy label, and final
   objective scores.
4. Show the instruction, turn sequence, captured reasoning, visible response,
   selected actions, and authoritative graph facts.
5. Require evidence-turn citations for every judgment.
6. Run the judge deterministically and repeat a fixed 10% sample.
7. Validate the rubric against a stratified, human-annotated subset before
   treating its scores as paper evidence.

## Frozen paired sampling design

The primary qualitative analysis uses seed `20260915` and selects 20 dataset
IDs independently within each of the four task/difficulty strata: BFS-normal,
BFS-hard, DFS-normal, and DFS-hard. The same selected IDs are then evaluated
under every model, state condition, and history policy. This produces:

```text
4 task/difficulty strata × 20 problem IDs
× 4 models × 4 state conditions × 2 history policies
= 2,560 judged trajectories
```

Selection is an ascending SHA-256 rank of the seed, task, difficulty, and
dataset ID. A disjoint 20-ID reserve is frozen for each stratum before judging;
it may be added only as a predeclared expansion when precision is inadequate.
The sampling manifest records the source file and hash for every selected
trajectory. It must never be sent to the judge because it contains treatment
metadata.

This paired design supports within-problem comparisons and prevents changes in
case difficulty from being mistaken for model, intervention, or history
effects. Deterministic metrics continue to use all 25,600 trajectories.

This focused design follows process-level evaluation rather than relying only
on final outcomes, while using explicit multidimensional rubrics and reference
facts. Relevant foundations include
[Let's Verify Step by Step](https://cdn.openai.com/improving-mathematical-reasoning-with-process-supervision/Lets_Verify_Step_by_Step.pdf),
[G-Eval](https://aclanthology.org/2023.emnlp-main.153/),
[Prometheus](https://openreview.net/forum?id=8euJaTveKw), and the multi-turn
evaluation design in
[MultiChallenge](https://aclanthology.org/2025.findings-acl.958/).

## Canonical prompt

The executable evaluation prompt is maintained at
[`../setup/llm_judge/prompts/llm_judge.txt`](../setup/llm_judge/prompts/llm_judge.txt).
