# Research results: consolidated evidence and paper readiness

Audit date: 21 September 2026. This report reviews existing local inference results, primary LLM judgments and selected recorded traces. It makes no new model calls and does not alter original results or judgments.

**BFS metric correction:** the stored runs were scored with a temporary strict
FIFO-head checker. The codebase has now been restored to the historical
AQA-Bench frontier-membership checker. The offline replay in
`analysis/recompute_original_aqa_bfs_metrics.py` recomputed the historical BFS
`acc` from the recorded `answer_list` without rerunning inference. Its audit
covered 12,800 BFS trajectories across 64 cells; `min_decov` and `sum_decov`
matched the stored values for all trajectories. The recovered per-trajectory
and cell summaries are in `bfs_original_aqa/`. Existing raw result files are
unchanged.

## 1. Research position

There is a substantial completed behavioral study here: external state reminders improve interactive traversal performance, with much larger gains in DFS than BFS. Structured reminders have the strongest aggregate results, but their advantage depends on task and model. Retaining earlier reminders helps PSR and SSR substantially. The recorded reasoning provides useful examples of lost queues, misread visited sets, confused backtracking, and correct actions despite faulty explanations.

**The major qualification discovered during this audit is in SRVC.** Its correction messages can present previous-turn state as a verified value to use going forward, alongside a different current STATE block. This occurs widely and is visibly adopted by the model in inspected examples. The existing SRVC result describes this implemented protocol; it does not isolate the cost or benefit of correctly time-aligned verification.

The primary inference and judge campaigns are complete. Judge reliability repeats and a documented human-validation study are not complete in the inspected artifacts. The paper can be organized around the behavioral results now, while keeping process scores exploratory and SRVC causal claims qualified.

## 2. Completion, provenance and scope

| Component | Verified state |
| --- | --- |
| Inference | 25,600 trajectories; 128 cells; exactly 200 unique cases per cell |
| Source shards | 192 results_final.json files, including both 4B and Gemma extensions |
| Pairing | Identical problem populations and graph structures across models, conditions and histories within task/difficulty |
| Independent problem units | 800 distinct graph structures in the full data; 80 in the judged sample |
| Primary judging | 2,560 judgments; 128 cells × 20 paired cases |
| Fresh judge extraction | 0 validation errors; 0 null rubric scores; 7 semantic warning flags |
| Reliability repeats | 0/246 selected repeats; the hash-threshold 10% rule produces 246, not exactly 256 |
| Judge provenance | claude-opus-4-6-thinking; one rubric hash and one schema hash; AGY versions 1.2.2–1.2.7 |
| Source linkage | Every sampled source hash, trajectory index and extracted objective metric checked against the current source |
| Legacy markers | 20 early judgments lack attempt_status.json, but retain judgment and provenance |
| Human calibration | No completed human-annotation/calibration report found in inspected analysis artifacts |

The organized `by_cell` tree is a copied analysis view of `confirmatory` and `confirmatory_extensions`. This audit reads that view, records its hashes and checks the judge linkage; it does not independently compare every copy with remote cluster storage. Source files and derived tables are listed in `source_manifest.json`.

Older `CELL_PERFORMANCE_RESULTS.md` and `TOKEN_BUDGET_CONTEXT_ANALYSIS.md` cover 96 cells / three models. They are historical partial reports, not the current four-model overview. The existing hypothesis-convergence table reports objective outcomes for the judged sample, not for all 25,600 trajectories. Those numbers must not be mixed with full-data results. The previous SSR–PSR analysis does cover all four models; its point estimates agree with this fresh audit.


## 3. Metrics: definitions, mathematics and research rationale

Our question is whether external state support helps models maintain and use task state over an interactive trajectory. A single score cannot distinguish reaching every node, following BFS/DFS, issuing admissible actions, recovering from errors, and doing so efficiently. We therefore separate **task achievement**, **algorithm adherence**, **interaction reliability**, and **exploration progress**. LLM judgments add interpretations of recorded reasoning; they do not replace these deterministic measures.

### 3.1 Provenance and notation

The AQA-Bench traversal scorer in this checkout returns `acc`, `min_decov` and `sum_decov`. Our long-horizon extension adds the attempt-level `objective` fields, including completion, validity, recovery and failure categories. Strict success is an interpretation of the existing `failure_none` field; zero-error success is a derived sensitivity measure added in this review. These distinctions concern the checked-out implementation, which includes local protocol changes, rather than asserting that every upstream AQA-Bench version uses identical semantics.

For one trajectory, let:

- $G=(V,E)$ be the graph, $n=|V|$, and $v_0$ the starting node.
- $a_1,\ldots,a_K$ be the accepted node actions; revisits count as actions but do not expand the visited set.
- $U_j=\{v_0,a_1,\ldots,a_j\}$, with $U_0=\{v_0\}$.
- $H$ be the recorded node history and $L=|H|$. Normally $L=K$; an unrecovered terminal `Invalid` entry can make $L=K+1$. Rejected attempts that are subsequently retried do not enter this accepted-action history.
- $R$ be the number of recorded attempt events, including accepted actions, rejected actions, format failures and context-exhaustion events. Let $z_t$ be attempt $t$'s outcome and $b_t=\mathbf{1}[z_t=\text{valid move}]$.
- $\mathbf{1}[\cdot]$ denote an indicator, equal to 1 when its condition holds and 0 otherwise.

**Action index and attempt index are different.** This is necessary to understand why a model can recover from an invalid attempt and still obtain a perfect accepted-action traversal score. An exception can also create an attempt event without a successful generation/request record, so request-history length is not always $R$.

### 3.2 AQA-Bench algorithm adherence: `acc` / `mean_acc`

In our non-teacher-forced runs, define $\ell$ as the length of the longest initial accepted-action sequence that follows the algorithm:

$$
\ell=\max\{k\le K: a_1,\ldots,a_k\text{ all satisfy the BFS/DFS checker}\},
\qquad P=\frac{\ell}{L}.
$$

Here the maximum refers to an uninterrupted prefix: once an action violates the algorithm, subsequent actions cannot increase $\ell$. The implementation initializes a canonical queue or stack and updates it only while the prefix is valid. It returns $P$ as `acc`; our `traversal_correctness` field stores the same value. A terminal invalid entry contributes to the denominator but not the numerator. The scorer requires a nonempty recorded history.

For the historical AQA-Bench BFS metric used for the corrected analysis, the
next action may be any node in the current frontier; the checker removes that
node from the frontier and appends newly discovered neighbors in the graph's
adjacency order. It therefore does not score a model against one arbitrary
left-to-right sibling ordering. For DFS, any unvisited neighbor of the current
node is admissible under the algorithm; if none remains, the action must return
to the stack parent. DFS does not require matching one arbitrarily chosen
sibling order.

**Why we need it.** State loss may preserve graph exploration while destroying the algorithm. A model can forget an older BFS queue item and immediately visit a newly discovered neighbor, eventually covering every node in the wrong order. Prefix correctness detects that loss of algorithm adherence, which coverage alone misses. It measures how long correct execution survives relative to the recorded sequence.

**Interpretation limits.** This is not the proportion of independently correct decisions across all attempts, not a whole-trajectory success probability, and not a direct test of internal memory. Later recovery receives no algorithmic credit. It is also length-sensitive: the same correct prefix gets a lower score if the model continues longer after its first error. Conversely, a short incomplete run can have a high prefix score. Report it alongside completion and interaction errors, not as a standalone measure of sustained success.

**Teacher-forcing distinction.** AQA-Bench also implements a different `acc` when teacher forcing is enabled:

$$
P_{\mathrm{TF}}=\frac{1}{L}\sum_{j=1}^{L}
\mathbf{1}[a_j\text{ is algorithm-consistent given the teacher history before }j].
$$

The reference state follows teacher actions rather than the model's accumulated errors; correctness can therefore be credited after an earlier wrong prediction. This evaluates decisions under externally corrected histories, not autonomous state maintenance. The present study uses non-teacher-forced trajectories, so its `acc` must not be interpreted using the teacher-forced definition. Legacy `mean_acc` values also require checking the run's teacher-forcing setting before comparison.

### 3.3 AQA-Bench residual uncovered fraction: `min_decov`

Define the fraction of graph nodes still unvisited after accepted action $j$:

$$
d_j=1-\frac{|U_j|}{n}.
$$

Since the visited set only grows, $d_j$ is nonincreasing. The native metric is

$$
D_{\min}=\min_{0\le j\le K}d_j=d_K.
$$

Thus `min_decov` is the final residual uncovered fraction, not a minimum over independent predictions. Lower is better; 0 means complete graph coverage. If there are no accepted moves, it remains $d_0=1-1/n$, because the starting node is already visited. An invalid terminal entry does not add a visited node.

**Why we need it.** Binary completion treats “missed one node” and “barely explored the graph” identically. `min_decov` distinguishes these degrees of incomplete progress, allowing us to see whether state support advances exploration even when it does not achieve completion. The derived final coverage fraction $1-D_{\min}=|U_K|/n$ can be easier to interpret, but is not a separate independent outcome.

**Interpretation limits.** It ignores traversal order, retry burden and how quickly nodes were discovered. A model can attain zero decoverage using the wrong algorithm. It normalizes by node count, but equal fractions on graphs of different structure or difficulty do not establish equal reasoning ability. Compare within task/difficulty before pooling.

### 3.4 AQA-Bench accumulated decoverage: `sum_decov`

The native non-teacher-forced implementation sums decoverage after each accepted action:

$$
D_{\Sigma}=\sum_{j=1}^{K}d_j
=\sum_{j=1}^{K}\left(1-\frac{|U_j|}{n}\right).
$$

It excludes initial decoverage $d_0$, rejected retry attempts and the terminal invalid entry. With no accepted moves the sum is zero, despite near-total exploration failure.

**Why it is useful.** At a comparable action horizon, a smaller sum indicates that fewer nodes remained undiscovered over the trajectory. Revisits that delay discovery keep decoverage high. It can reveal exploration inefficiency and prolonged stagnation that final coverage obscures. Necessary DFS backtracking also contributes to this sum, so it is not itself a count of mistakes.

**Critical limitation.** Lower is not unconditionally better across unequal or prematurely terminated runs. A run that stops after one move may accumulate less decoverage than a successful run that continues. For example, on a five-node graph, discovering one new node on each of four moves yields decoverage $(0.6,0.4,0.2,0)$, so $D_{\Sigma}=1.2$. Stopping after the first move yields $D_{\Sigma}=0.6$, even though three nodes remain undiscovered. The early failure is not more efficient.

Therefore, the lowest observed `sum_decov` is not automatically the best
result. A trajectory that stops after one action can accumulate a small sum
simply because it ends early. Interpret `sum_decov` together with completion,
final coverage (or `min_decov`) and trajectory length.

Report native `sum_decov` as a supporting diagnostic together with completion, final decoverage and trajectory length. Do not rank conditions by its unconditional mean alone. A future fixed-horizon area measure could extend the last decoverage value to a common horizon, but that would be a separately specified derived metric, not the stored AQA-Bench value. Teacher-forced decoverage uses teacher prefixes and also needs to be distinguished from autonomous exploration.

### 3.5 Coverage completion: `completion` / `completed`

$$
C=\mathbf{1}[U_K=V]=\mathbf{1}[D_{\min}=0].
$$

`completion` is numeric; `completed` is the corresponding Boolean. Their mean is the fraction of trajectories that visit every node.

**Why we need it.** This answers the task-achievement question: does state support enable the model to finish exploration within the protocol's step/retry/context limits? It gives an interpretable whole-episode endpoint and prevents a high prefix score on an incomplete run from being mistaken for success.

**Interpretation limits.** It does not require BFS/DFS order or error-free interaction. The stopping limits are part of the evaluated protocol: failing to complete within them is not proof that completion would be impossible with unlimited attempts. Completion is exactly linked to zero final decoverage, so these are complementary binary/graded descriptions, not independent corroborating measurements.

### 3.6 Strict traversal success: `failure_none`

$$
S=\mathbf{1}[C=1\ \land\ P=1].
$$

The implementation assigns `failure_type = none` when coverage is complete and algorithm accuracy is 1; the numeric `failure_none` is therefore exactly $S$.

**Why we need it.** Our task is algorithmic traversal, not merely visiting nodes. This endpoint requires both complete exploration and an entirely correct recorded traversal sequence. It is a strong primary behavioral endpoint for evaluating whether state support sustains correct task execution.

**Interpretation limits.** “Strict” refers to the accepted traversal, not every generated attempt. The model may first output an invalid action, receive feedback and then produce a correct accepted action. If the remaining accepted sequence is perfect, $S=1$. The name `failure_none` consequently must not be paraphrased as “no errors of any kind.” Judge reasoning/state errors and malformed state reports can also coexist with $S=1$.

### 3.7 Zero-error traversal success: derived sensitivity measure

Let $I$ be recorded invalid-action attempts and $F$ recorded format failures. This review defines

$$
S_0=\mathbf{1}[C=1\ \land\ P=1\ \land\ I=0\ \land\ F=0].
$$

**Why we need it.** This separates successful execution that depends on environmental retries from execution without recorded action/format rejection. State support could improve the final accepted sequence while leaving a large correction burden. Comparing $S$ with $S_0$ exposes that distinction; it is especially relevant to interpreting SRVC.

**Interpretation limits.** This is a retrospective sensitivity endpoint, not a preregistered metric or a native AQA-Bench field. “Zero error” here means zero recorded parser/action errors, not flawless reasoning, full adherence to every prose instruction, or accurate MY_STATE reports. A parseable verbose answer can pass the action parser while violating an output-only instruction. Keep the operational definition next to the label.

### 3.8 Valid moves and valid-move rate

$$
M=\sum_{t=1}^{R}b_t,\qquad
V_{\mathrm{rate}}=
\begin{cases}M/R,&R>0,\\ 0,&R=0.\end{cases}
$$

These correspond to `valid_moves` and `valid_move_rate`. A valid move is accepted by the environment, not necessarily correct under BFS/DFS.

In this implementation, DFS permits moves to neighbors of the current node. BFS permits nodes already visited or adjacent to any visited node; it does not restrict acceptance to the FIFO queue head. This accommodates moving between BFS frontier nodes that need not be adjacent to each other. It also means revisiting a known node can be environmentally valid but algorithmically wrong.

**Why we need it.** Validity separates interface/environment failures from algorithm failures. High validity with low prefix correctness indicates that the model can produce admissible actions but cannot maintain or apply the required traversal order. Low validity suggests additional position, adjacency, or action-selection problems.

**Interpretation limits.** The acceptance sets differ across tasks, so raw BFS and DFS validity rates do not measure the same degree of constraint satisfaction. Retried invalid and format failures, as well as context-exhaustion events, count in $R$. Validity is neither coverage nor a reasoning-quality score.

### 3.9 Attempts, errors and recovery: long-horizon diagnostics

The stored counts are

$$
F=\sum_t\mathbf{1}[z_t=\text{format failure}],\quad
I=\sum_t\mathbf{1}[z_t=\text{invalid action}],\quad
X=\sum_t\mathbf{1}[z_t=\text{context exhausted}],
\qquad R=M+F+I+X.
$$

`rounds` is $R$. `format_failures` counts failures to parse an acceptable action representation; `invalid_action_attempts` counts parsed but inadmissible actions; `context_exhaustions` counts recorded context-limit exceptions. Missing or incorrect MY_STATE reports have their own verifier statuses and are not automatically action-parser format failures.

**Why we need them.** Counts explain the cost behind a final outcome. They distinguish failure to express an action, failure to choose an admissible action and infrastructure/context termination. Rounds capture the interaction burden, including retries. This prevents attributing every low completion score to state maintenance.

**Limits.** Longer trajectories have more opportunities for errors; compare counts with lengths and task/difficulty. Fewer rounds can indicate efficient success or early failure, so it is not an unconditional improvement. Context-exhaustion events are distinct from recorded completions touching the 4K token cap.

For recovery, let $e_t=1-b_t$, and define the number of contiguous error episodes and subsequent recoveries:

$$
B=\sum_{t=1}^{R}\mathbf{1}[e_t=1\ \land\ (t=1\ \lor\ e_{t-1}=0)],
\qquad
J=\sum_{t=2}^{R}\mathbf{1}[b_t=1\ \land\ e_{t-1}=1].
$$

These are `error_streaks` and `recoveries_after_error`. The stored `recovery_rate` is $J/B$ when $B>0$, and 0 when $B=0$.

**Why we need recovery.** The history-policy and correction interventions aim partly to help the model use feedback. Recovery quantifies whether a rejected-attempt episode is followed by an accepted move. It separates trajectories that repair an interaction error from those that repeatedly fail and terminate.

**Limits.** Recovery means return to environmental validity, not restoration of the BFS/DFS algorithm or correction of the model's reasoning. A trajectory with no errors receives stored recovery rate 0 despite needing no recovery. Therefore a low all-trajectory mean is not automatically poor recovery ability. For an explicit repair analysis, report the number of trajectories with $B>0$, and distinguish their mean $J/B$ from the episode-weighted ratio $\sum_iJ_i/\sum_iB_i$. Neither should silently replace the stored metric.

The `failure_*` indicators are a mutually exclusive summary of `failure_type`, not counts of every problem encountered. The implementation checks success first, then terminal context/format/action failure, then algorithm deviation, then max steps, then incomplete traversal. Their frequencies describe that priority rule; for example, `failure_algorithm_deviation = 0` does not prove no earlier deviation occurred if a terminal failure category took precedence. Event counts and traces are necessary for causal interpretation.

### 3.10 Aggregation and how the metrics answer different questions

For any numeric per-trajectory metric $m_i$, AQA-Bench's aggregation uses an arithmetic mean across trajectories:

$$
\overline m=\frac{1}{N}\sum_{i=1}^{N}m_i.
$$

The aggregate names include `mean_acc`, `mean_min_decov` and `mean_sum_decov`. In particular, `mean_acc` is the mean of trajectory ratios $\ell_i/L_i$, not necessarily the pooled ratio $\sum_i\ell_i/\sum_iL_i$. Similarly, mean valid-move rate weights trajectories equally, whereas pooled valid moves per attempt weights longer trajectories more. Our balanced cells contain equal numbers of cases, but combining different shard sizes still requires trajectory weighting rather than an unweighted mean of shard summaries.

Within-problem intervention effects use

$$
\widehat\Delta_m=\frac{1}{N_{\mathrm{pairs}}}
\sum_i\left(m_{i,\mathrm{intervention}}-m_{i,\mathrm{reference}}\right).
$$

Pairing holds problem identity, model, task, difficulty and history policy fixed for state-condition contrasts. History contrasts hold condition fixed instead. Repeated observations of a graph across conditions/models are dependent, so uncertainty must preserve graph clustering; the bootstrap used below does that. For binary metrics, multiply the difference by 100 to obtain percentage points. Lower values are preferable for residual decoverage and error counts, subject to the stopping/exposure caveats above; higher is preferable for completion, algorithm adherence and success.

| Research question | Metrics needed | Why another metric alone is insufficient |
| --- | --- | --- |
| Does external state help finish exploration? | Completion and final decoverage | Completion alone hides partial progress; decoverage alone hides traversal order. |
| Does it preserve the required algorithm? | Prefix correctness and strict success | Coverage can succeed in the wrong order; a high prefix can belong to an incomplete episode. |
| Does success depend on retries? | Strict versus zero-error success, invalid/format counts, rounds | The accepted-action score excludes recovered invalid attempts. |
| Does feedback help repair failures? | Error episodes, recoveries, conditional recovery summaries and trace inspection | An accepted recovery need not restore algorithmic correctness or accurate beliefs. |
| Does exploration make steady progress? | Accumulated decoverage with final decoverage, completion and length | Early stopping can artificially lower accumulated decoverage. |
| Do improvements reflect state reasoning? | Objective metrics plus judged state/coherence dimensions and cited traces | Behavioral outcomes alone do not identify internal causes; judge scores need validation. |

For a concrete contrast, consider a five-node tree with edges $0\! -\!1,0\! -\!2,1\! -\!3,2\! -\!4$. BFS from 0 requires accepted actions $(1,2,3,4)$. The sequence $(1,3,2,4)$ visits every node and all actions are environmentally admissible, but its correct prefix has length 1: $C=1$, $P=1/4$, $S=0$, and valid-move rate can be 1. Conversely, a rejected attempt followed by the correct sequence $(1,2,3,4)$ gives $C=P=S=1$, but $S_0=0$ and validity $4/5$ when there is exactly one rejected attempt. These are different research outcomes, not competing descriptions of the same notion of success.

### 3.11 Implementation references and intervention interpretation

Definitions were checked against [the traversal scorer and objective construction](AQA-Bench/aqa/benchmarks/traverse.py:185), [BFS validity and queue checking](AQA-Bench/aqa/benchmarks/bfs.py:65), [DFS validity and stack checking](AQA-Bench/aqa/benchmarks/dfs.py:63), and [benchmark aggregation](AQA-Bench/aqa/benchmarks/benchmark.py:166).

Two intervention boundaries remain essential when interpreting these metrics:

- **Retain versus clear:** only injected user-message text is removed under clear. Earlier graph observations and visible assistant replies remain. Separately captured reasoning is recorded for analysis but is not replayed as assistant history by the wrapper.
- **PSR versus SSR:** the same state fields are rendered differently. Labels, ordering, punctuation, line breaks and delimiters change together. Neither supplies a BFS queue/frontier; DFS receives the stack. The intervention is not equal in algorithmically relevant information across tasks.

## 4. Full-data behavioral results

Each condition contributes 6,400 trajectories, equally weighted across the four models, tasks, difficulties and histories.

| Condition | Coverage | Prefix score | Strict traversal success | Valid moves | Zero-error success |
| --- | --- | --- | --- | --- | --- |
| PSR | 48.67% | 46.56% | 29.69% | 92.73% | 24.66% |
| RAW | 16.81% | 30.56% | 7.62% | 80.88% | 4.05% |
| SRVC | 45.50% | 48.87% | 32.86% | 89.92% | 18.09% |
| SSR | 51.86% | 51.57% | 35.91% | 94.74% | 29.47% |

SSR has the largest overall coverage and strict-success rates. SRVC is better than PSR on prefix and strict success but worse on coverage; a single universal ranking would hide this distinction. Of trajectories counted as strict successes, 229 RAW, 322 PSR, 412 SSR and 945 SRVC trajectories contain recoverable invalid or format errors. This particularly affects how SRVC is described.

### Paired effects and uncertainty

Differences below are percentage points with exploratory 95% percentile intervals. Each contrast contains 6,400 matched pairs, but only 800 distinct graph clusters. We resample exact graph structures within difficulty, carrying repeated model/history observations together: 5,000 resamples, seed 20260921. These are conditional on the tested models, prompts and runs. They do not capture run-to-run variation or justify multiplicity-adjusted significance claims. The graph populations happen to total 800 distinct structures, so 25,600 trajectories are not 25,600 independent test problems.

| Contrast | Coverage Δ [95% interval] | Prefix Δ | Strict success Δ |
| --- | --- | --- | --- |
| PSR - RAW | +31.86 [30.14, 33.55] | +16.00 [14.95, 17.06] | +22.06 [20.33, 23.72] |
| SSR - RAW | +35.05 [33.19, 36.84] | +21.02 [19.81, 22.22] | +28.28 [26.22, 30.27] |
| SRVC - RAW | +28.69 [26.70, 30.73] | +18.31 [17.04, 19.57] | +25.23 [23.42, 27.06] |
| SSR - PSR | +3.19 [2.12, 4.23] | +5.01 [4.36, 5.64] | +6.22 [5.31, 7.14] |
| SRVC - SSR | -6.36 [-7.45, -5.27] | -2.71 [-3.39, -2.07] | -3.05 [-4.05, -2.06] |

### Task is the central moderator

| Task | Condition | Coverage | Prefix score | Strict success |
| --- | --- | --- | --- | --- |
| BFS | PSR | 24.50% | 14.67% | 1.25% |
| BFS | RAW | 10.94% | 10.46% | 0.38% |
| BFS | SRVC | 16.41% | 13.69% | 2.91% |
| BFS | SSR | 24.53% | 16.73% | 1.81% |
| DFS | PSR | 72.84% | 78.45% | 58.13% |
| DFS | RAW | 22.69% | 50.65% | 14.88% |
| DFS | SRVC | 74.59% | 84.04% | 62.81% |
| DFS | SSR | 79.19% | 86.42% | 70.00% |

DFS improves sharply: SSR raises strict success from 14.88% to 70.00%. BFS remains difficult: all four conditions stay below 3% strict success, even though SSR achieves 24.53% coverage and 96.09% valid moves. Successful exploration and correct BFS execution are plainly different outcomes.

SSR versus PSR improves DFS coverage by 6.34 points and strict success by 11.88 points, but BFS coverage by only 0.03 points and strict success by 0.56 points. Supplying a DFS stack while withholding a BFS queue is consistent with this asymmetry. Task differences, graph populations and prompts also differ, so this is not an isolated causal test of stack versus queue support.

### Model heterogeneity

Normal and hard strata both retain the aggregate ordering in strict success. Hard graphs lower absolute performance; difficulty also changes graph properties, so this is not a pure horizon-length effect.

| Difficulty | Condition | Coverage | Prefix | Strict success |
| --- | --- | --- | --- | --- |
| hard | PSR | 38.97% | 41.68% | 23.62% |
| hard | RAW | 9.03% | 26.86% | 4.06% |
| hard | SRVC | 38.62% | 46.57% | 28.81% |
| hard | SSR | 43.62% | 47.67% | 31.06% |
| normal | PSR | 58.38% | 51.44% | 35.75% |
| normal | RAW | 24.59% | 34.25% | 11.19% |
| normal | SRVC | 52.38% | 51.16% | 36.91% |
| normal | SSR | 60.09% | 55.48% | 40.75% |

| Model | Condition | Coverage | Prefix | Strict success |
| --- | --- | --- | --- | --- |
| gemma-4-e4b-it | PSR | 77.81% | 56.14% | 48.12% |
| gemma-4-e4b-it | RAW | 41.88% | 37.05% | 18.25% |
| gemma-4-e4b-it | SRVC | 63.19% | 55.21% | 49.38% |
| gemma-4-e4b-it | SSR | 79.25% | 60.67% | 48.62% |
| qwen3-1.7b | PSR | 20.25% | 29.21% | 7.56% |
| qwen3-1.7b | RAW | 3.62% | 19.80% | 0.50% |
| qwen3-1.7b | SRVC | 27.00% | 40.89% | 16.88% |
| qwen3-1.7b | SSR | 25.25% | 35.65% | 13.81% |
| qwen3.5-2b | PSR | 31.81% | 42.99% | 21.62% |
| qwen3.5-2b | RAW | 0.88% | 25.41% | 0.56% |
| qwen3.5-2b | SRVC | 31.44% | 40.47% | 19.81% |
| qwen3.5-2b | SSR | 37.62% | 51.03% | 34.69% |
| qwen3.5-4b | PSR | 64.81% | 57.90% | 41.44% |
| qwen3.5-4b | RAW | 20.88% | 39.96% | 11.19% |
| qwen3.5-4b | SRVC | 60.38% | 58.90% | 45.38% |
| qwen3.5-4b | SSR | 65.31% | 58.95% | 46.50% |

Qwen3.5-2B shows the largest SSR–PSR strict-success improvement (+13.06 points). Gemma's corresponding gain is only +0.50 points. SRVC exceeds SSR for Qwen3-1.7B on strict success (16.88% versus 13.81%), despite its aggregate disadvantage. These are model-specific observations, not evidence of a monotonic parameter-count effect or of training specialization. Checkpoint identities are preserved in `long_horizon_results/MODEL_PROVENANCE.json`; the results alone do not establish a specialization mechanism.

### History policy

Retain minus clear, full-data paired effects in percentage points:

| Condition | Coverage Δ [95% interval] | Prefix Δ | Strict success Δ |
| --- | --- | --- | --- |
| RAW | +0.88 [-0.22, 1.97] | +1.05 [0.26, 1.83] | +0.44 [-0.34, 1.22] |
| PSR | +15.97 [14.41, 17.50] | +4.85 [3.96, 5.72] | +6.06 [4.75, 7.28] |
| SSR | +19.03 [17.62, 20.44] | +4.68 [3.85, 5.50] | +8.31 [7.00, 9.56] |
| SRVC | +0.69 [-0.94, 2.25] | +1.62 [0.72, 2.59] | +3.28 [1.94, 4.66] |

RAW has no injected state to retain, so its two histories function as repeated controls. Its small differences must not be interpreted as an injection-retention effect. Relative to that RAW control difference, the retention effect on coverage is:

| Condition | Retention interaction versus RAW, coverage points |
| --- | --- |
| PSR | +15.09 [13.25, 16.91] |
| SSR | +18.16 [16.44, 19.88] |
| SRVC | -0.19 [-2.12, 1.84] |

Retained reminders have a substantial coverage benefit in PSR and SSR. SRVC has no comparable coverage gain, but does show a positive strict-success difference; “history does not matter for SRVC” would be too broad. Post-treatment trace length and state-report behavior do not isolate why history matters.

## 5. LLM judgments: convergence and limits

Each condition has 640 judged trajectories. Scores are ordinal 1–5 ratings; means and the equal-weight four-score composite are descriptive summaries, not a validated continuous psychological scale. Keep state tracking and algorithmic coherence visible instead of reporting only the composite.

| Condition | State tracking | Algorithm/action | History/feedback | Visible response | Composite |
| --- | --- | --- | --- | --- | --- |
| PSR | 2.747 | 2.644 | 2.847 | 3.167 | 2.851 |
| RAW | 1.619 | 1.639 | 1.698 | 2.314 | 1.818 |
| SRVC | 2.517 | 2.556 | 2.523 | 2.750 | 2.587 |
| SSR | 2.919 | 2.867 | 2.955 | 3.394 | 3.034 |

| Contrast | Composite Δ [graph-cluster 95% interval] |
| --- | --- |
| PSR - RAW | +1.03 [0.88, 1.19] |
| SSR - RAW | +1.22 [1.03, 1.41] |
| SRVC - RAW | +0.77 [0.63, 0.90] |
| SSR - PSR | +0.18 [0.10, 0.27] |
| SRVC - SSR | -0.45 [-0.56, -0.34] |

The SSR–PSR composite difference is +0.381 in DFS and −0.016 in BFS. This reinforces the task-specific behavioral interpretation rather than a general structure advantage. SRVC's lower score also includes visible-report and correction-following problems, so it is not a pure measure of traversal reasoning.

The composite correlates with prefix score at r=0.813 overall, r=0.700 within BFS and r=0.771 within DFS. Algorithmic coherence has the strongest overall association (r=0.857). These are descriptive pooled correlations with repeated problem observations, not independent-sample significance tests. Condition/model labels and aggregate scores are withheld, but the actual prompt formatting and SRVC tags remain visible. The judge sees actions and authoritative reference facts even though aggregate outcome scores are withheld; correlation is therefore convergent evidence, not independent proof of evaluator validity.

There are 25 complete-coverage trajectories scoring at most 2/5, and 15 trajectories scoring at least 4/5 without strict traversal success. No trajectory scoring at least 4 is coverage-incomplete. This is largely compatible with the difference between coverage, algorithm correctness and graded process quality; disagreement is not automatically judge error.

### Dominant failure labels

| Condition | State loss | Mixed | No dominant failure | Algorithm deviation |
| --- | --- | --- | --- | --- |
| RAW | 388/640 (60.6%) | 208/640 (32.5%) | 22/640 (3.4%) | 22/640 (3.4%) |
| PSR | 262/640 (40.9%) | 170/640 (26.6%) | 148/640 (23.1%) | 51/640 (8.0%) |
| SSR | 287/640 (44.8%) | 105/640 (16.4%) | 197/640 (30.8%) | 46/640 (7.2%) |
| SRVC | 202/640 (31.6%) | 306/640 (47.8%) | 102/640 (15.9%) | 18/640 (2.8%) |

State loss is the most common single RAW label (60.6%). SSR has the largest no-dominant-failure rate (30.8%). But SSR has more state-loss labels than PSR (44.8% versus 40.9%), while mixed labels fall. The mutually exclusive classification cannot measure the incidence of every underlying failure. There are no `history_misuse` dominant labels in the extracted campaign; that does not prove history misuse is absent.

SRVC has 47.8% mixed labels. This is consistent with interacting state, report and correction problems, but the temporal-conflict audit below prevents attributing the mixture solely to intrinsic model limitations.

### Warnings and reliability

All seven warnings were inspected against relevant prompts, replies and captured reasoning. Five assign `none` while naming a first reasoning failure; they mostly describe correct action sequences with reasoning/state mistakes. Two assign `response_quality_failure` with a null first reasoning-failure turn; these may be compatible with a formatting-only problem. The flags are review heuristics, not seven invalid judgments. `dominant_failure` and “consequential reasoning failure” need clearer adjudication rules. Details are in `TRACE_REVIEW.md`; no labels have been overwritten.

Paired sensitivity checks remove both sides of any pair touching a flagged judgment. Aggregate contrast directions remain unchanged: warning-excluded composite differences are +1.033 (PSR–RAW), +1.214 (SSR–RAW), +0.766 (SRVC–RAW), +0.179 (SSR–PSR) and −0.446 (SRVC–SSR). This is a narrow robustness check; it does not validate the unflagged 2,553 judgments. Repeatability is still unmeasured (0/246 repeats), and this agent's trace review is not a blinded independent human-validation study. Confidence scores are not calibrated probabilities of correctness.

### Sampling caution

The judged sample shares 80 graphs across models, conditions and histories. The full-data and judged objectives are close but not identical: SSR–PSR coverage is +3.19 points in the full data and +1.72 points in the judged sample. The full data includes the sample; agreement is not independent replication. Prior hypotheses written after seeing these outcomes remain exploratory. The frozen reserve can test newly frozen process claims only if it has not already informed selection or analysis.

## 6. SRVC implementation and temporal-conflict audit

The verifier records the model's claimed pre-action current node and visited set, compares these with pre-action ground truth, and emits a correction on the next request. Comparing the earlier report to earlier ground truth is appropriate. The difficulty is the next-turn wording: the old state is described as the verified value to use “going forward,” immediately after a current-state block with updated values. A model can reasonably interpret that as overriding the new state.

Example: Gemma BFS-hard problem 122, retained history, zero-based turn 1, trajectory `07dbea2e389985bdb067afed`:

```text
[STATE]
current_node: 5
visited: [0, 5]
[/STATE]
[CORRECTION] You stated your current node as '5', but the verified
current node is '0'. Use the verified value going forward.
... The verified visited set is [0].
Adjacent nodes: [0, 15].
```

The recorded reasoning says the correction overrides the state block, then reports current_node 0 and visited [0]. A DFS example (`045152d92af2ee273895a26f`, turn 10) uses an old corrected node 9 instead of current node 2 and selects nonadjacent node 1 rather than the observed neighbor 9. These directly demonstrate the ambiguity being adopted; they do not estimate the aggregate counterfactual harm.

| Audit quantity | Count |
| --- | --- |
| SRVC trajectories with at least one conflicting temporal value | 4625/6400 (72.27%) |
| Recorded requests with any correction | 42741/127702 |
| Requests with old/current node or visited-set mismatch | 27370 (21.43% of recorded requests) |
| Current-node conflicts | 24836 |
| Conflicting corrected node equals previous prompt current node | 24836/24836 |
| Reply explicitly reports the old corrected node | 15898/24836 (64.01%) |
| Reply explicitly reports the current STATE node | 3724/24836 |

These counts use a deterministic comparison of values in actual served prompts. “Conflict” means different temporal references presented together; it does not mean the verifier compared the previous report against the wrong timestamp. Reply extraction uses the first complete MY_STATE block, so duplicated blocks and omitted reports limit the reply percentages. Repeated requests within a trajectory are dependent. Exposure is endogenous: errors trigger corrections, so affected-versus-unaffected outcome differences would not identify causal harm.

There is also an output-instruction tension: the system asks for only a boxed node while the first SRVC user prompt requires a state report. Inspected traces explicitly deliberate over these competing demands. This is an additional protocol feature, not evidence that the model would fail under a consistent state-report instruction.

Across 127,702 recorded SRVC reports, 83,237 are marked verified, 33,295 incorrect, 11,067 missing and 103 malformed. There are 42,745 recorded correction emissions versus 42,741 correction-bearing successful request records; the environment can emit a correction before a request ends in an exception, so these counters need not match. The report-status stream and transitions are in `srvc_diagnostics.json`. For example, 23,646 incorrect reports are followed by another incorrect report and 7,777 by a verified report. These transitions describe this protocol; they do not measure the causal effectiveness of a clean correction intervention.

**Paper consequence:** retain the observed SRVC numbers, explicitly describe the temporal ambiguity and instruction tension, and avoid “verification hurts because of cognitive burden” as a settled result. To make a clean mechanistic verification claim, clarify pre-action report timing, explicitly label retrospective corrections, tell the model to act on the current state, reconcile output instructions, and evaluate a separately versioned protocol. This review does not modify the harness or launch that experiment.

## 7. Trace-level evidence

This review inspects relevant failure/action turns from 17 distinct primary judgments: one case nearest the median composite for each condition × task (ties broken by trajectory ID), up to two cases in selected score/outcome-disagreement categories, and all seven warning cases. Empty disagreement categories produce no cases. This is a reproducible illustrative selection, not a representative prevalence study. It is supplemented by four previously selected PSR/SSR paired contrasts, whose saved request sequences were checked against the current original records.

The main trace observations are:

1. **Queue loss under BFS:** a Gemma RAW trace visits all nodes but loses a queued sibling at turn 1 and proceeds depth-first. Completion alone would miss the failure.
2. **Confusion despite supplied state:** a PSR DFS trace labels node 1 unvisited while the same prompt lists it as visited; the paired SSR trace uses the same facts correctly and backtracks to 4.
3. **Reading the stack is insufficient:** a counterexample SSR trace correctly identifies parent 3, then skips to nonadjacent 1 because 3 is already visited. This is an algorithm-application error, not missing state alone.
4. **Correct actions can coexist with incorrect explanations:** warning cases contain perfect accepted-action sequences alongside misidentified current nodes or visited membership. This is a useful role for process inspection beyond outcome scoring.
5. **Visible replies can carry working state:** successful BFS examples include queue summaries in visible responses, which remain in future context under both policies. Their contribution has not been isolated experimentally.
6. **SRVC can inject competing temporal values:** the model sometimes explicitly accepts an old correction over the current state. This changes the interpretation of mixed failures.
7. **Repetitive captured reasoning occurs in both successes and failures:** repetition alone is not a reliable failure marker. An SSR DFS median case succeeds despite extensive repetition; other traces repeat an incorrect conclusion.

Recorded reasoning is observable generated text, not direct access to an internal causal mechanism. Cite actual turns and actions; use the judge's prose as an interpretation to check.

## 8. Token and context diagnostics

Fresh counts include all four models. A cap request records exactly 4,096 completion tokens. “Near context” is explicitly defined here as prompt_tokens + completion_tokens ≥ 95% of 32,768. The old partial report's near-context counts do not reproduce under this definition (old Qwen2B/4B counts 95/4; fresh 48/1), so use this recomputation and its recorded definition. No missing usage dictionaries were found.

| Model | Requests | 4K requests | Trajectories touching 4K | Near-context requests | Recorded context-exhaustion events | Maximum total context |
| --- | --- | --- | --- | --- | --- | --- |
| gemma-4-e4b-it | 128,098 | 1 | 1/6400 | 0 | 0 | 8,944 |
| qwen3-1.7b | 143,704 | 1 | 1/6400 | 0 | 0 | 6,840 |
| qwen3.5-2b | 123,946 | 7,255 | 2,701/6400 | 48 | 48 | 32,672 |
| qwen3.5-4b | 132,006 | 1,606 | 1,073/6400 | 1 | 2 | 31,719 |

Qwen3.5-2B contacts the completion cap in 42.20% of trajectories; Qwen3.5-4B in 16.77%. Qwen3-1.7B and Gemma each have only one cap-contact trajectory. Thus neither completion caps nor context exhaustion explain failures across all models. The requests omit finish_reason, so cap contact is not proven length termination. Recorded context-exhaustion events are a different measure from near-capacity successful requests. Token counts, path length and visible verbosity are outcomes as well as possible contributors; they are not controlled mediators.

## 9. Claims to carry into the paper

| Claim | Assessment |
| --- | --- |
| External state support improves observed traversal outcomes | Strong descriptive behavioral evidence across the complete paired dataset; effect magnitude is task/model dependent |
| SSR is better than PSR on average | Supported; focus on DFS and heterogeneity, not universal superiority or isolated formatting causality |
| Retaining injected reminders helps | Supported for PSR/SSR coverage; specify that other conversational history remains |
| BFS remains a bottleneck | Strong; very low strict success despite high move validity and better coverage |
| State loss is the principal internal cause | Too strong; it is the most common RAW judge label, with concrete trace examples, not a causal decomposition |
| Verification itself is harmful | Not established; SRVC bundles reporting, instruction tension and temporally ambiguous feedback |
| LLM scores validate the mechanism | Too strong; scores converge with outcomes but share action/reference evidence, lack repeats and human calibration |
| More parameters yield better state maintenance | Not identified by these four model checkpoints |
| Current findings are confirmatory because folders say confirmatory | Not justified; analysis/hypothesis timing determines confirmatory status |
| All evaluation work is finished | Primary inference and judging yes; repeat reliability and human validation remain |

## 10. Recommended paper structure and remaining decisions

The strongest current narrative is: **state support substantially improves interactive traversal, but the benefit depends on whether the supplied representation contains and preserves the state the task requires.** Lead with behavior and the BFS/DFS asymmetry, then representation and history. Use process scores and traces as explanatory evidence. Present SRVC as an implemented protocol with a newly documented validity limitation, rather than the decisive test of verification overhead.

A compact result sequence:

1. Full-data coverage, prefix and strict success; put task-separated strict success in the main figure.
2. PSR–SSR paired effects with graph-cluster uncertainty and model heterogeneity.
3. Retention effects and condition interactions, with RAW as a repeated control.
4. Four judge dimensions and failure labels, explicitly exploratory.
5. A small trace panel showing a positive pair, a counterexample, and the SRVC temporal ambiguity.
6. Robustness/limitations: retry-tolerant success, zero-error sensitivity, token caps, judge validation and protocol confounds.

Before final paper claims:

- **First decision: scope the SRVC claim.** Either report the current protocol with its limitation, or perform a separately versioned, time-aligned follow-up if a clean verification comparison is central. Filtering affected cases is not an adequate substitute because exposure depends on prior errors.
- **Finish evaluator validation:** adjudicate the seven flagged cases under clarified definitions, complete the selected repeat pass if retaining the promised reliability protocol, and run a stratified blinded human review that includes unflagged cases, successes, failures and SRVC conflicts. Repeats test consistency; human review tests correctness. Preserve original judgments and record any adjudicated layer separately.
- **Freeze the analysis specification before further claims:** primary behavioral endpoint, planned contrasts, clustering, multiplicity handling and the status of the ordinal judge dimensions. The intervals here are exploratory; a later plan cannot make these already-seen results preregistered.
- **Resolve metric language in the manuscript:** rename the prefix metric accurately; describe retry-tolerant strict success; remove “planned” wording from the completed experimental setup; keep model names/checkpoint provenance and PSR/SSR/SRVC labels consistent.

A new full inference campaign is not needed merely to begin writing the supported RAW/PSR/SSR results. A clean new SRVC comparison is needed only if the paper aims to identify verification's effect apart from the documented protocol ambiguity.

## 11. Evidence index and reproduction

- `TASKS.md`: completed review checklist and remaining research tasks.
- `summary.json`: full and judged summaries, paired intervals, task/model/history breakdowns, failure distributions and correlations.
- `objective_cells.csv`: all 128 cells recomputed from trajectories.
- `objective_trajectories.csv`: compact 25,600-row analysis table with source references and hashes.
- `source_manifest.json`: 192 source hashes.
- `judge/`: fresh immutable-source extraction, audit, full rationales and paired descriptive tables. Its original normal-approximation contrast intervals are not the graph-cluster intervals used in this report.
- `supplement.json`: zero-error success, history interactions and paired warning-exclusion sensitivity.
- `correction_audit.json`: temporal-conflict counts and exact example prompts/replies.
- `srvc_diagnostics.json`: report-status and transition counts.
- `TRACE_REVIEW.md` and `trace_review_cases.json`: reviewed cases and source material.
- `paired_excerpt_checks.json`: fresh verification of the four existing paired trace examples.
- `results_overview.png` / `.svg`: task-separated overview for discussion, not a final publication figure.

Reproduce from the repository root with a Python environment containing NumPy:

```sh
./setup/judge extract long_horizon_results/llm_judge/campaigns/paired_seed_20260915_n20 --output-dir analysis/research_state_20260921/judge
python analysis/research_state_20260921/analyze.py
python analysis/research_state_20260921/srvc_diagnostics.py
python analysis/research_state_20260921/correction_audit.py
python analysis/research_state_20260921/supplement.py
python analysis/research_state_20260921/write_report.py
python analysis/research_state_20260921/write_traces.py
python analysis/research_state_20260921/plot.py
```

The main analysis asserts coverage, uniqueness, graph pairing, equality of duplicated metric/objective fields, the strict-success definition and all sampled source hashes/indices/objectives. It does not claim an independent reimplementation of every environment metric or a manual audit of every trace. Plot generation additionally requires Matplotlib and is provided in `plot.py`.
