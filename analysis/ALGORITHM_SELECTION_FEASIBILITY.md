# Self-designed search and memory: recursive self-improvement feasibility

Date: 2026-10-10. Status: code and literature analysis; no new model inference.
The user clarified that the intended experiment is recursive self-improvement:
the model examines the environment and objective, constructs a search procedure
from its knowledge, and designs what to store and retrieve to support execution.
Worked examples and choosing between named BFS/DFS algorithms are not required.

## Decision

Feasible as a separate protocol, but not a valid drop-in modification of the
current BFS/DFS study. Finish the complementary H100 follow-ups under their
existing manifests. Reuse their execution infrastructure for the new experiment;
replace the task contract and evaluation before interpreting algorithm choice.

Three levels should be separated:

1. **Task adaptation:** design a procedure and memory for the current task.
2. **Iterative agent improvement:** use measured feedback to revise a reusable
   procedure and memory design across development tasks, with frozen model weights.
3. **Recursive self-improvement in the stronger sense:** improved versions also
   change the mechanism that proposes or evaluates subsequent improvements.

The requested idea supports levels 1 and 2 directly. It does not demonstrate
level 3 merely by generating a plan or storing reflections. Start with level 2;
measure transfer and improvement before making a stronger recursive claim.

## Findings in this checkout

| Component | Current behavior | Consequence |
| --- | --- | --- |
| `setup/configs/prompts/p1_concise_legacy.yaml` | Names BFS/DFS and spells out queue/backtracking steps | Removing only the name still prescribes the algorithm. |
| `AQA-Bench/experiment/runner.py` | Sets `NUM_EXAMPLES=0`, `TEACHER_FORCING=False`, and `WEAK_TG_CHANCES=0` | The current study does not supply worked demonstrations. A boxed output example is only a format example. |
| `AQA-Bench/aqa/benchmarks/benchmark.py` | Sequential example initialization selects the final test cases and later rolls in teacher traces from evaluated cases | Do not directly reuse this as a fixed, disjoint few-shot split. It can make later cases depend on earlier evaluation instances. |
| Same benchmark module | Concurrent evaluation rejects nonzero `num_examples` | Enabling examples requires explicit support for immutable per-worker demonstrations; changing a YAML value is insufficient. |
| `bfs.py` and `dfs.py` | BFS accepts nodes adjacent to any visited node; DFS accepts neighbors of the current node | The model does not face the same decision problem in the two environments. |
| `traverse.py` | Strict success requires completion and perfect adherence to the configured algorithm | A successful alternative strategy can be classified as algorithm deviation. |
| `state_injection/injectors.py` | Queue/stack reminders expose algorithm-specific control state | These are strategy cues, not neutral memory support for an algorithm-choice test. |

Concrete counterexample: take edges `(0,1), (0,2), (1,3)`. After visiting 1,
selecting 2 is legal in the BFS environment but illegal in the DFS environment.
This difference survives deleting every occurrence of the words BFS and DFS.
Similarly, “visit every node” alone does not uniquely identify the best search
method without specifying movement, expansion, memory, and stopping costs.

## Proposed pilot

Use one environment in which all candidate strategies have the same legal
operations and receive the same observations. A practical design is an abstract
search interface: the model selects a discovered, unexpanded state; the harness
returns its successors and whether the objective is satisfied. Include explicit
cost accounting. If the desired setting is physical navigation instead, every
strategy must pay for traversing edges and backtracking under the same rules.
Do not combine these two action models in one comparison.

Use tasks with explicit objectives and budgets. Examples include finding an
unweighted shortest path, finding any feasible goal under an expansion budget,
and finding a goal under a frontier-memory limit. Vary goal depths and branching
structure. Do not label DFS “correct” merely because a goal is deep: performance
depends on branch ordering and available observations. A fully informed oracle
is an upper-bound comparator, not a fair input to the model.

Give the model the objective, observable interface, legal operations, and resource
budget, without naming an algorithm or prescribing queue/stack behavior. Ask it
to produce a versioned procedure and memory specification: fields, initialization,
write/update/delete rules, retrieval rules, and termination logic. A model may
rediscover a known algorithm; that is useful adaptation, not evidence of algorithmic
novelty. Inspect the executable behavior rather than its chosen algorithm name.

Start with a bounded JSON memory tool API and model-authored policies. Let the
model choose field names and structures rather than offering only queue/stack
templates. If the research question requires executable algorithm synthesis,
add generated code behind the same API in an isolated process with time and
memory limits. Natural-language plans alone cannot establish correct implementation.
The evaluator, ground truth, budget accounting, and test access remain external.

Use a 2-by-2 design on matched cases to separate the effects:

| Search procedure | Memory policy | Purpose |
| --- | --- | --- |
| Fixed | Fixed | Reference agent |
| Model-designed | Fixed | Benefit from procedure design |
| Fixed | Model-designed | Benefit from memory design |
| Model-designed | Model-designed | Joint effect and interaction |

Run the fixed-procedure cells separately for BFS and DFS. Compare the joint cell
before refinement and after a predeclared number of refinement rounds; also use
an independent best-of-N generation baseline with the same total generation and
evaluation budget. This tests whether feedback helps beyond spending more compute.
All cells see the same observations and retain the same permitted memory capacity.
An observation transcript is also memory: budget it consistently to prevent it
from making the external storage intervention irrelevant.

A small initial pilot can use one model, 30 development graphs, a separate
30-graph validation set, three refinement rounds, and 100 untouched test graphs.
These are feasibility settings, not a power calculation. Freeze them before
launch, repeat with independent seeds if viable, then expand to the four models.
The new pilot is not included in the 25,600-trajectory H100 campaign.

Primary measurements: task success under a fixed budget, solution validity,
path quality where applicable, expansion count, peak frontier size, total model
calls/tokens, and wall time. Compare to always-BFS and always-DFS, and report
performance regret relative to the better reference on each instance, allowing
ties. Report the oracle gap separately. Algorithm-trace similarity may be a
diagnostic; it must not define success for an unconstrained strategy.

Use this improvement loop: propose procedure and memory version; execute on
development cases; independently measure failures and costs; ask the model to
diagnose and revise; promote candidates using a fixed validation rule; repeat.
The validation set is part of development because repeated selection can overfit
it. Freeze the selected version before a single final test evaluation. Keep all
candidate hashes, parent versions, feedback, costs, and promotion decisions.

Separate per-episode working memory from reusable procedural knowledge. Reset
working memory for every graph; carry only the frozen learned procedure and
memory policy into the test phase. Do not share mutable memory between concurrent
trajectories. If later testing online lifelong learning, declare the task order
and sequential update protocol as a separate experiment.

Measure memory omissions, incorrect stored facts, stale entries, retrieval misses,
and their relationship to invalid moves or failures, using the hidden reference
state only for evaluation. Distinguish better memory content from merely storing
more tokens. Test relabeling, unseen graph structures, deeper graphs, and smaller
memory budgets. Gains on reused development graphs alone are not transfer.

## What can be reused

Reuse model adapters, isolated worker sessions, paired graph selection, immutable
manifests, server orchestration, trace logging, checkpoints, and outcome analysis.
Add a shared task/environment API, algorithm-neutral prompts, model-owned memory
operations, a procedure executor, a versioned refinement controller, and
objective-based scoring. Existing injectors supply harness-designed state; they
do not already implement autonomous memory design.
A new protocol ID is appropriate; the current manifest validator hardcodes
`traversal_vi_v1`, so new support must preserve old protocol validation and hashes.
No changes to the prepared H100 comparison are required for this analysis.
Its 95% VRAM setting concerns inference capacity; it does not establish that
the models can synthesize useful policies or predict the cost of refinement.
Profile one development round before scheduling the full new experiment.

## Related primary sources

These are scope-level comparisons from primary abstracts, not reproductions or
full method audits. The broad concept already has substantial related work;
the useful research question here is whether smaller models can jointly improve
search and memory under controlled observation and storage budgets.

- [Reflexion](https://arxiv.org/abs/2303.11366): uses task feedback and stored
  linguistic reflections to improve later trials without weight updates. It
  motivates a reflection baseline, not a claim of invented memory architecture.
- [A-MEM](https://arxiv.org/abs/2502.12110): dynamically organizes and links memory
  notes. Adaptive memory organization is related but does not by itself establish
  autonomous synthesis of the entire search-and-memory procedure.
- [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954): iteratively modifies
  agent code and empirically evaluates candidates. It is relevant to executable
  agent improvement, with results in coding rather than this traversal setting.
- [MemEvolve](https://arxiv.org/abs/2512.18746): jointly evolves experiential
  knowledge and memory architecture. This directly overlaps the memory-design
  direction, so a broad claim of being first to let agents design memory would
  be unjustified. Our proposed graph-based causal comparisons need their own evidence.

- [Rice, The Algorithm Selection Problem](https://docs.lib.purdue.edu/cstech/99/):
  foundational framing for choosing algorithms based on problem characteristics
  and a performance criterion.
- [Yao et al., Tree of Thoughts](https://arxiv.org/abs/2305.10601): search over
  intermediate reasoning states with evaluation and exploration; useful context,
  but distinct from asking a model to infer an algorithm from demonstrations.
- [Herr et al., LLM-First Search](https://arxiv.org/abs/2506.05213): the authors
  propose model-controlled exploration versus predefined search strategies and
  evaluate Countdown and Sudoku. This is a closer conceptual connection to
  adaptive search. Its reported outcomes do not establish feasibility or gains
  for our SLM traversal pipeline. Only the abstract-level claims were reviewed
  here; this is not a reproduction or a detailed paper audit.
