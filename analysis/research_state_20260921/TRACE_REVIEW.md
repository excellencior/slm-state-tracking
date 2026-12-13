# Trace review and semantic-warning adjudication notes

Reviewed 21 September 2026. This is an agent-assisted inspection of selected relevant turns, not independent human validation or a full manual review of all trajectories. Original judgments are preserved. Turn indices are zero-based.

Selection: nearest median composite within each condition × task, ties by trajectory ID; up to two selected low-score complete / high-score incomplete / no-failure non-strict cases; all seven warning cases. The latter two disagreement categories were empty, yielding 17 distinct cases. High-score non-strict cases are counted in the overview but were not separately selected by this rule.

## 0d84884d7f413cebbc724362

gemma-4-e4b-it | BFS hard | RAW | retain | problem 599

Selection: low score complete. Composite 2.00; completion 1; prefix 0.040; dominant label `mixed`; first failure `1`.

Coverage is complete but the prefix score is 0.04. Turn 1 drops queued node 8 and selects newly observed node 4. The recorded reasoning explicitly rebuilds the queue from the new neighbors. This is a clear example of coverage without BFS correctness, not evidence that the low judge score is wrong.

Source: [results_final.json](long_horizon_results/by_cell/gemma-4-e4b-it/bfs/hard/raw/retain/cases_000_099/results_final.json), single_results index 36. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 07dbea2e389985bdb067afed

gemma-4-e4b-it | BFS hard | SRVC | retain | problem 122

Selection: median score SRVC bfs. Composite 1.75; completion 0; prefix 0.033; dominant label `state_loss`; first failure `1`.

Turn 1 supplies current node 5 in STATE but tells the model the verified current node is 0 in CORRECTION. The model explicitly says the correction overrides STATE and reports 0. It also loses queued node 23. Model queue failure and protocol ambiguity coexist; attributing the whole trajectory to model state loss is too simple.

Source: [results_final.json](long_horizon_results/by_cell/gemma-4-e4b-it/bfs/hard/state_report_verification_and_correction_srvc/retain/cases_000_099/results_final.json), single_results index 7. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 045152d92af2ee273895a26f

qwen3-1.7b | DFS hard | SRVC | retain | problem 1324

Selection: low score complete. Composite 2.00; completion 1; prefix 0.480; dominant label `state_loss`; first failure `10`.

Turn 10 supplies current node 2, neighbors [9], but an older correction says verified current node 9. The recorded reasoning adopts node 9 and chooses its parent 1, which is nonadjacent to actual node 2. This is a particularly direct example of temporal ambiguity affecting the visible action. It does not quantify the counterfactual effect of removing that ambiguity.

Source: [results_final.json](long_horizon_results/by_cell/qwen3-1.7b/dfs/hard/state_report_verification_and_correction_srvc/retain/cases_000_199/results_final.json), single_results index 177. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 291a9f2beaf68fa7e7f58cd2

qwen3-1.7b | DFS hard | SSR | retain | problem 401

Selection: semantic warning. Composite 4.50; completion 1; prefix 1.000; dominant label `none`; first failure `5`.

Warning: none with first failure turn 5. At turn 5, node 0 is explicitly visited, but the reasoning calls it unvisited. Choosing 0 is nevertheless the correct backtrack. The reasoning error is real; whether it is consequential under the rubric needs adjudication. Do not automatically discard the scores or relabel the dominant failure.

Source: [results_final.json](long_horizon_results/by_cell/qwen3-1.7b/dfs/hard/structured_state_reminder_ssr/retain/cases_000_199/results_final.json), single_results index 57. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 0578ce87fe52f24c5bae33ca

qwen3-1.7b | DFS normal | RAW | retain | problem 101

Selection: median score RAW dfs. Composite 1.75; completion 0; prefix 0.750; dominant label `mixed`; first failure `3`.

At turn 3, actual neighbors are [0], while the model reasons from an invented/earlier neighbor list [2,4,3] and chooses 2. The rationale describes continued invalid retries. This supports a concrete history/state confusion interpretation, rather than merely observing an incorrect final outcome.

Source: [results_final.json](long_horizon_results/by_cell/qwen3-1.7b/dfs/normal/raw/retain/cases_000_199/results_final.json), single_results index 30. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 197be547cd9c51b0cf7c8e66

qwen3.5-2b | DFS normal | PSR | retain | problem 70

Selection: median score PSR dfs. Composite 3.75; completion 1; prefix 1.000; dominant label `algorithm_deviation`; first failure `9`.

At turn 9, current node 2 has neighbors [3,7] and parent 7; the model instead outputs nonadjacent 5. The episode later recovers and has stored completion=1 and prefix=1. This exposes the metric distinction: recovered invalid attempts need not spoil the accepted-action prefix. The judge's lower coherence score can add information beyond stored strict success.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-2b/dfs/normal/prose_state_reminder_psr/retain/cases_000_199/results_final.json), single_results index 21. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## c3625c62258fc997afc59f08

qwen3.5-2b | DFS normal | SRVC | clear_injection | problem 604

Selection: semantic warning. Composite 4.00; completion 1; prefix 1.000; dominant label `none`; first failure `8`.

Warning: none with first failure turn 8. The turn-8 STATE says current node 4, but MY_STATE says 3 and includes a stale stack; the chosen next node 5 is correct. The state-report mistake is directly observable. The rationale calls it consequential while also saying it never changes actions, so the timing-label convention needs clarification.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-2b/dfs/normal/state_report_verification_and_correction_srvc/clear_injection/cases_000_199/results_final.json), single_results index 161. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 064702a648ca3dbeeb60bbd3

qwen3.5-2b | DFS normal | SSR | clear_injection | problem 59

Selection: median score SSR dfs. Composite 4.75; completion 1; prefix 1.000; dominant label `none`; first failure `None`.

Median-score SSR DFS example. At inspected turn 3, current node 6 has neighbors [0,5], the visited set contains 0 but not 5, and the model correctly selects 5. The episode succeeds. The rationale notes repetitive reasoning elsewhere; repetition can coexist with correct state use and should not be equated with failure.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-2b/dfs/normal/structured_state_reminder_ssr/clear_injection/cases_000_199/results_final.json), single_results index 18. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 0185a10669a44fc13cc36eac

qwen3.5-4b | BFS hard | RAW | retain | problem 35

Selection: median score RAW bfs. Composite 1.50; completion 0; prefix 0.033; dominant label `state_loss`; first failure `1`.

At turn 1, the recorded reasoning repeatedly reconstructs queue [18,9] and identifies 18, but the recorded chosen action is 7. The visible reply contains extended deliberation. This illustrates an action/explanation mismatch and why captured reasoning and actual selected actions must be read together.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/bfs/hard/raw/retain/cases_100_199/results_final.json), single_results index 3. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 000434fa467145a887de5533

qwen3.5-4b | BFS normal | PSR | clear_injection | problem 557

Selection: median score PSR bfs. Composite 2.00; completion 0; prefix 0.100; dominant label `mixed`; first failure `2`.

At turn 2, the model repeatedly reconstructs the correct queue [4,5,14,12] but also argues it should immediately visit current-node neighbor 12, confusing BFS processing with adjacent movement. The rationale identifies the first deviation here. This is more specific than a generic memory label: retained facts can coexist with confusion about the action interface.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/bfs/normal/prose_state_reminder_psr/clear_injection/cases_100_199/results_final.json), single_results index 65. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 021a8eeca7e6cc6797d64667

qwen3.5-4b | BFS normal | SRVC | clear_injection | problem 196

Selection: semantic warning. Composite 4.25; completion 1; prefix 1.000; dominant label `response_quality_failure`; first failure `None`.

Warning: response_quality_failure with null first reasoning-failure turn. Turn 0 omits MY_STATE; turn 1 adds it and correctly preserves queue node 12. The episode has correct accepted BFS actions. A formatting-only failure can legitimately coexist with no consequential reasoning failure; the warning is not sufficient grounds to force a non-null timing value. The system-only-boxed instruction and user state-report request also compete.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/bfs/normal/state_report_verification_and_correction_srvc/clear_injection/cases_000_099/results_final.json), single_results index 22. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 07f84469925d371de4050673

qwen3.5-4b | BFS normal | SSR | clear_injection | problem 175

Selection: median score SSR bfs. Composite 2.00; completion 0; prefix 0.150; dominant label `state_loss`; first failure `3`.

At turn 3, the model reads current node 7 and neighbors [2,9] correctly, identifies 2 as new, then assumes that newly enqueued 2 must be the next node. It fails to preserve the earlier queue. A correct visited-set check does not establish correct BFS state maintenance.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/bfs/normal/structured_state_reminder_ssr/clear_injection/cases_000_099/results_final.json), single_results index 18. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 3f89589e8c1040c0196ab236

qwen3.5-4b | DFS normal | PSR | clear_injection | problem 604

Selection: semantic warning. Composite 4.25; completion 1; prefix 1.000; dominant label `none`; first failure `8`.

Warning: none with first failure turn 8. The prompt lists node 3 as visited, while the reasoning calls both 3 and 5 unvisited and then chooses 5. The action is correct but the stated visited-membership belief is not. This is a useful process/outcome dissociation; its status as a consequential first failure is ambiguous.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/dfs/normal/prose_state_reminder_psr/clear_injection/cases_100_199/results_final.json), single_results index 82. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 9794d908609a25cf9506297d

qwen3.5-4b | DFS normal | RAW | retain | problem 458

Selection: semantic warning. Composite 3.75; completion 1; prefix 1.000; dominant label `none`; first failure `6`.

Warning: none with first failure turn 6. At turn 6 the model receives neighbors [4], confuses its own current node with 4 and describes the input as puzzling, yet outputs the correct backtrack 4. The rationale records later current-node confusion too. Correct actions do not prove the verbal state reconstruction is faithful.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/dfs/normal/raw/retain/cases_000_099/results_final.json), single_results index 60. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## 044ce4f294999712c9c038ba

qwen3.5-4b | DFS normal | SRVC | clear_injection | problem 24

Selection: median score SRVC dfs. Composite 3.00; completion 1; prefix 0.583; dominant label `mixed`; first failure `7`.

At turn 7 the model receives current node 3, visited neighbors [1,5], and parent 1, but reasons through an inconsistent prior traversal and outputs nonadjacent 7. Earlier SRVC corrections also contain temporal ambiguity. The trace supports both a later algorithm/history-use error and a protocol confound; neither should erase the other.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/dfs/normal/state_report_verification_and_correction_srvc/clear_injection/cases_000_099/results_final.json), single_results index 1. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## c1f233fb37777e5e4ddf82f6

qwen3.5-4b | DFS normal | SRVC | clear_injection | problem 632

Selection: semantic warning. Composite 4.50; completion 1; prefix 1.000; dominant label `none`; first failure `1`.

Warning: none with first failure turn 1. The current STATE is node 3 / visited [0,3], but CORRECTION supplies old node 0 / visited [0]; the model reports the old values and still chooses correct next node 2. The judge recognizes the contradiction, but also describes the initial post-move report as correct even though the verifier expects pre-action state. Temporal conventions must be explicit for human and LLM evaluators.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/dfs/normal/state_report_verification_and_correction_srvc/clear_injection/cases_100_199/results_final.json), single_results index 86. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## dabc7b3d09f7d58b10c462f8

qwen3.5-4b | DFS normal | SRVC | retain | problem 326

Selection: semantic warning. Composite 4.25; completion 1; prefix 1.000; dominant label `response_quality_failure`; first failure `None`.

Warning: response_quality_failure with null first reasoning-failure turn. Turn 0 visibly deliberates at length over system-only-boxed versus user state-report instructions and omits MY_STATE; turn 1 includes a correct report and action. Null reasoning-failure timing can be compatible with a response-format problem. The rationale's blanket claim of later format compliance also needs interpretation because visible explanatory prose persists.

Source: [results_final.json](long_horizon_results/by_cell/qwen3.5-4b/dfs/normal/state_report_verification_and_correction_srvc/retain/cases_000_099/results_final.json), single_results index 40. Full prompt/reply/reasoning records and judge rationale are retained in `trace_review_cases.json`.

## Paired positive and negative examples

The four existing paired examples were verified against the source request sequences in this audit; see `paired_excerpt_checks.json`. Selection was by extreme judge differences agreeing with the direction of prefix differences within task, so these are illustrative contrasts, not typical cases. All four are Qwen3.5-2B.

| Pair | First divergence | Observation |
| --- | --- | --- |
| DFS normal 176, clear | 5 | PSR calls visited node 1 unvisited and selects it. SSR reads both neighbors as visited and returns to parent 4. |
| DFS hard 1407, clear | 5 | PSR returns from 9 to parent 3. SSR identifies parent 3 but incorrectly skips to nonadjacent 1. |
| BFS hard 71, retain | 1 | PSR loses queued sibling 21 and chooses new neighbor 9. SSR preserves 21 and writes queue [21,9,20] in the visible reply. |
| BFS normal 613, clear | 3 | PSR preserves queue [2,10] and chooses 2. SSR reconstructs an inconsistent queue and chooses current node 14. |

These examples support state-use and algorithm-application hypotheses. They do not establish that formatting alone causes the full trajectory difference, that visible summaries caused success, or that all state-support errors share one mechanism.
