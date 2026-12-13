# Structured versus Prose State Reminders: primary exploratory analysis

Analysis date: 20 September 2026. This is a retrospective analysis of existing runs, motivated by an observed result. It is not a preregistered confirmation and introduces no new inference or judge calls.

## What the evidence supports

Structured State Reminder has a modest aggregate advantage over Prose State Reminder. The clearest benefit is in depth-first search, especially for Qwen3.5-2B. Breadth-first search shows a small improvement in the correct traversal prefix but almost no improvement in graph completion or judged reasoning quality. The defensible explanation is that explicit state fields may make already-supplied information easier to apply, particularly the depth-first stack. The present experiment does not identify which formatting feature causes that improvement.

The previous dashboard's broad wording, “structured reminders are the most consistently effective,” needs this qualification. Structured reminders win on the mean; they do not win for every model, problem, history policy, or outcome.

## 1. Evidence base and checks

The full comparison contains **6,400 matched pairs / 12,800 trajectories**, covering four models, two traversal tasks, two difficulty levels and two history policies, with 200 problems in each of 32 paired strata. It includes the extended 4B and Gemma runs. The reasoning analysis contains **640 matched pairs / 1,280 judged trajectories**, with 20 sampled problems per stratum. It is the Prose/Structured subset of the completed 2,560-judgment campaign.

Pairs match model, task, difficulty, history policy and original dataset index. The analysis verifies equal graph structure, system instruction, recorded initial sampling settings and relevant environment flags within every pair. It rejects duplicate IDs, checks the same problem population across models/history within task and difficulty, and verifies the judged source file hashes and exact objective scores against the original results. Both conditions are loaded from all available shards, including cases 100–199.

Uncertainty is estimated using 10,000 bootstrap resamples, seed 20260920. The resampling unit is the exact graph (nodes and edges), grouped by difficulty. All observations of that graph across models and histories move together. There are 800 distinct full-data graphs and 80 judged graphs; the 6,400 and 640 pairs must not be treated as independent problem draws. Intervals are percentile 95% intervals, conditional on these four models, the chosen prompt and these runs. They are exploratory and not adjusted for many comparisons. They do not capture judge unreliability, decoding variability, training differences or population shift.

Reproduction: `research-results-dashboard/analyze_reminder_representation.py` (Python with NumPy). Outputs are under `research-results-dashboard/dist/evidence/`: `reminder-analysis.json`, `full-pairs.csv`, `judged-pairs.csv`, `source-manifest.json`, and four paired example files. Source paths, row indices and SHA-256 hashes allow auditing back to the original artifacts. The browser report links these artifacts directly.

## 2. What actually changes between the reminders?

The injector implementations supply the same semantic fields: current node and visited set; depth-first search also receives the current stack. Neither supplies a breadth-first queue, frontier or next action. At the same state, a representative depth-first reminder is:

```text
Prose State Reminder:
Reminder: so far you have visited 0, 1, 4, 5, 6. You are currently at 5.
Your current DFS stack is: 0 → 6 → 4 → 5.

Structured State Reminder:
[STATE]
current_node: 5
visited: [0, 1, 4, 5, 6]
dfs_stack: [0, 6, 4, 5]
[/STATE]
```

The intervention changes **labels, field order, boundaries, punctuation, line breaks and tokenization together**. In particular, the structured reminder puts the current node before the visited set; prose puts the visited set first. Calling this a pure “structure effect” is stronger than the design warrants. Once actions diverge, the two conditions also encounter different states and observations. Their information fields are equivalent by construction, not their entire realized conversations.

Implementation evidence: `AQA-Bench/aqa/state_injection/injectors.py`, `RecencyRepeatInjector` and `RegistryInjector`; a numbered snapshot is in `source-excerpts.txt`.

## 3. Objective behavior across all problems

The environment's **completion** means all graph nodes were visited, regardless of traversal order. **Correct traversal prefix score** is the number of actions before the first algorithm deviation divided by the recorded action-sequence length. It is not the fraction of independently correct decisions across the whole trace. **Strict success**, added in this analysis, requires both complete graph coverage and a prefix score of 1.0. The definitions are traceable to `traverse.py:189–233` and `traverse.py:282–328`.

| Outcome | Prose | Structured | Difference and 95% interval |
|---|---:|---:|---:|
| Complete graph coverage | 48.67% | 51.86% | +3.19 percentage points [2.11, 4.27] |
| Mean correct traversal prefix | 46.56% | 51.57% | +5.01 percentage points [4.37, 5.65] |
| Strict success | 29.69% | 35.91% | +6.22 percentage points [5.31, 7.14] |
| Valid-move rate | 92.73% | 94.74% | +2.01 percentage points [1.53, 2.50] |
| Format failures per trajectory | 0.317 | 0.198 | −0.119 [−0.149, −0.089] |
| Invalid actions per trajectory | 0.800 | 0.661 | −0.139 [−0.188, −0.091] |

Structured reminders rescue graph completion in 652 matched pairs and lose it in 448; 5,300 pairs tie on that binary measure. They improve the prefix score on 2,299 pairs, worsen it on 1,395, and tie on 2,706. This is an average advantage with substantial individual reversals.

## 4. Where the advantage occurs

| Full-data comparison | Coverage difference | Prefix-score difference | Strict-success difference |
|---|---:|---:|---:|
| Breadth-first search | +0.03 percentage points | +2.05 | +0.56 |
| Depth-first search | +6.34 percentage points | +7.97 | +11.87 |
| Qwen3-1.7B | +5.00 percentage points | +6.44 | +6.25 |
| Qwen3.5-2B | +5.81 percentage points | +8.04 | +13.06 |
| Qwen3.5-4B | +0.50 percentage points | +1.05 | +5.06 |
| Gemma 4 E4B Instruction-Tuned | +1.44 percentage points | +4.53 | +0.50 |

The breadth-first coverage interval spans −1.28 to +1.31 percentage points, while the depth-first interval is +4.72 to +7.97. The Qwen3.5-4B prefix interval spans −0.06 to +2.15 points. Thus neither a universal improvement nor a simple parameter-size explanation is supported.

Structured reminders improve prefix means in 25 of 32 individual strata, and coverage means in only 15 of 32. Hard problems have a larger aggregate prefix gain (+5.99 points) than normal problems (+4.04); this is descriptive and does not isolate graph size from other difficulty properties.

The format advantage in coverage is +4.72 points with retained injections and +1.66 with cleared injections. The paired difference between these format effects is +3.06 points [1.09, 5.00]. For prefix score, the corresponding interaction is −0.17 points [−1.30, 0.92]. Retained structured records may help eventual coverage, but there is no clear interaction for the strict initial sequence score. Earlier graph observations and visible assistant replies remain under both history policies; clearing injections does not erase the full conversation.

## 5. Reasoning scores and evidence against an overly simple explanation

| Judge measure (1–5) | Prose | Structured | Difference and 95% interval |
|---|---:|---:|---:|
| Mean of four rubric dimensions | 2.851 | 3.034 | +0.182 [0.104, 0.263] |
| State-tracking quality | 2.747 | 2.919 | +0.172 [0.092, 0.250] |
| Algorithmic reasoning and action coherence | 2.644 | 2.867 | +0.223 [0.138, 0.308] |
| History and feedback use | 2.847 | 2.955 | +0.108 [0.008, 0.211] |
| Visible-response quality | 3.167 | 3.394 | +0.227 [0.145, 0.309] |

The overall score advantage is **+0.381 for depth-first search but −0.016 for breadth-first search**. Qwen3.5-2B contributes +0.488; the three other model-specific score differences are much smaller and their intervals include zero. The overall judge mean wins on 243 pairs, loses on 202 and ties on 195. The full behavioral dataset is stronger support than the sampled coverage difference (+1.72 points), whose interval includes zero.

The single dominant-failure labels also complicate the story. State loss rises from 262/640 (40.9%) to 287/640 (44.8%), while mixed failures fall from 170 (26.6%) to 105 (16.4%) and no dominant failure rises from 148 (23.1%) to 197 (30.8%). These mutually exclusive labels cannot count all underlying failure events. The data support improved average state use, but do not support the claim that structured reminders simply reduce the prevalence of the “state loss” category.

The campaign has seven semantic warnings and zero completed repeat judgments. Two paired comparisons in this analysis touch flagged judgments. Excluding those pairs leaves the overall difference at +0.179 [0.101, 0.259]. This sensitivity check does not replace human validation or repeatability measurement.

The judge was blinded to condition/model labels and withheld outcomes, but saw the actual served prompts and replies. Therefore it could see the formatting intervention. Its descriptions are interpretations of recorded text, not observations of an internal cognitive process. One illustrative judgment calls a verbose visible response fully compliant even though the system requested only a boxed node. That is a concrete reason to audit the rubric rather than equate schema validity with evaluator accuracy.

## 6. Most plausible explanation, and its limits

**Easier use of explicit fields is the leading hypothesis.** Separating `current_node`, `visited` and `dfs_stack` may reduce confusion between the current state, previously generated text, visited membership and stack position. Depth-first search can use the supplied stack to find the parent for backtracking. Breadth-first search still needs to maintain an absent queue, so formatting the visited set cannot directly solve its main memory requirement. The strong depth-first concentration is consistent with this account. It does not independently prove it: the tasks differ in graph populations, prompts and decision requirements.

**Shorter generation is an associated observation.** On the judged pairs, the mean per-trajectory average completion tokens per request falls from 1,063 to 799; visible reply length falls from 223 to 72 characters. These could reflect fewer loops, different response styles or more successful paths. They are downstream outcomes, not controlled mediators. Shorter is not inherently better: some successful breadth-first examples preserve useful queue summaries in visible replies.

**A simple shorter-input explanation is weak.** At the first request, where observations and state match, structured prompts use on average 0.375 *more* tokens (range −3 to +3). Later average prompt lengths fall from 1,083 to 845 tokens, but those comparisons mix different paths, histories and response lengths. This does not demonstrate that the structured reminder itself saves context. Request records do not preserve `finish_reason`, so this analysis cannot infer token-limit termination from an absent field.

**Published work supports plausibility, not the specific cause.** Sclar et al. show that meaning-preserving prompt formatting can materially change model performance, with weak transfer of format preferences across models. This is directly relevant to the model-dependent effects here. [Sclar et al., ICLR 2024](https://arxiv.org/abs/2310.11324).

Liu et al. show that context position affects information retrieval in long contexts. That motivates checking how state is retrieved and distinguished, but both reminders here occupy the latest user turn, so generic recency alone cannot explain the structured-versus-prose contrast. [Liu et al., TACL 2024](https://aclanthology.org/2024.tacl-1.9/).

Zheng et al. document judge biases, including verbosity and position effects. Their findings motivate independent behavioral outcomes and evaluator checks; they do not establish the magnitude or direction of bias for this campaign's judge. [Zheng et al., NeurIPS 2023](https://arxiv.org/abs/2306.05685).

## 7. Inspectable examples, including counterexamples

Four paired examples are linked in the browser report, with original prompts, visible replies, captured reasoning, objective attempt records and full judge rationales. Turn numbers below are zero-based. Selection is reproducible: within each task and direction, choose the largest judge-score difference that agrees in direction with the prefix-score difference, breaking ties lexicographically. These are illustrative extremes, not representative samples; all four happen to be Qwen3.5-2B.

- **Depth-first, normal problem 176, cleared injections, turn 5:** both reminders say node 1 is visited and the parent of node 5 is 4. Under prose, the model explicitly calls 1 unvisited and chooses 1. Under structure, it recognizes both neighbors as visited and chooses parent 4. This directly illustrates misapplication of supplied state.
- **Breadth-first, hard problem 71, retained injections, turn 1:** prose chooses newly observed node 9, losing queued node 21. Structure chooses 21 and includes a queue summary in the visible reply. The retained summary offers a plausible additional channel for later performance, although no ablation isolates it.
- **Breadth-first counterexample, normal problem 613, cleared injections, turn 3:** prose preserves queue `[2, 10]` and chooses 2; structure chooses the current node 14 and later loops. A structured visited set does not guarantee queue retention.
- **Depth-first counterexample, hard problem 1407, cleared injections, turn 5:** prose correctly returns from 9 to parent 3. Structure recognizes parent 3 but chooses nonadjacent node 1. Correctly reading the record does not guarantee correctly applying the algorithm.

These observations were checked against the actual served messages, recorded replies and captured reasoning at the first divergent action. Judge prose is exposed separately so readers can assess disagreements.

## 8. The smallest experiment that would explain why

Use the same held-out graphs and a frozen prompt. At identical replayed decision states, cross field order (current node first versus visited first) with rendering (prose versus labelled lines), then remove the outer state tags as a separate comparison. Match values, observations, history and token lengths as closely as possible and report the remaining token difference. Measure correct next action and explicit state extraction, especially visited-set membership and parent selection. Replay isolates the immediate decision; follow with a small end-to-end run to test accumulated effects.

To test the proposed task asymmetry, separately add an explicit breadth-first queue to both formats. This changes the information intervention and must be labelled as a new diagnostic condition. To test the visible-memory explanation, compare identical supplied visible state summaries across formats instead of attributing naturally different replies to the injection alone. Repeat judge evaluations and manually inspect paired positive and negative examples before using process-score claims as central paper evidence.

**Suggested paper wording:** “Across 6,400 matched problem comparisons, structured state reminders improved complete coverage by 3.19 percentage points and strict traversal success by 6.22 points relative to prose reminders. Benefits were concentrated in depth-first search and varied across models. Paired trace inspection is consistent with more reliable application of explicitly labelled state, while the current design does not separate labels, ordering, delimiters, tokenization or induced response style.”
