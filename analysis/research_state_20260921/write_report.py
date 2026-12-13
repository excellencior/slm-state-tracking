from pathlib import Path
import json
P=Path(__file__).resolve().parent
s=json.loads((P/'summary.json').read_text());su=json.loads((P/'supplement.json').read_text());cor=json.loads((P/'correction_audit.json').read_text());sr=json.loads((P/'srvc_diagnostics.json').read_text())
lines=[]
def add(t=''):lines.append(t)
def table(headers,rows):
 add('| '+' | '.join(headers)+' |');add('| '+' | '.join(['---']*len(headers))+' |')
 for r in rows:add('| '+' | '.join(map(str,r))+' |')
 add()
def pct(x):return f'{100*x:.2f}%'
def ci(d,scale=100):return f"{d['delta']*scale:+.2f} [{d['low']*scale:.2f}, {d['high']*scale:.2f}]"
add('''# Research results: consolidated evidence and paper readiness

Audit date: 21 September 2026. This report reviews existing local inference results, primary LLM judgments and selected recorded traces. It makes no new model calls and does not alter original results or judgments.

## 1. Research position

There is a substantial completed behavioral study here: external state reminders improve interactive traversal performance, with much larger gains in DFS than BFS. Structured reminders have the strongest aggregate results, but their advantage depends on task and model. Retaining earlier reminders helps PSR and SSR substantially. The recorded reasoning provides useful examples of lost queues, misread visited sets, confused backtracking, and correct actions despite faulty explanations.

**The major qualification discovered during this audit is in SRVC.** Its correction messages can present previous-turn state as a verified value to use going forward, alongside a different current STATE block. This occurs widely and is visibly adopted by the model in inspected examples. The existing SRVC result describes this implemented protocol; it does not isolate the cost or benefit of correctly time-aligned verification.

The primary inference and judge campaigns are complete. Judge reliability repeats and a documented human-validation study are not complete in the inspected artifacts. The paper can be organized around the behavioral results now, while keeping process scores exploratory and SRVC causal claims qualified.

## 2. Completion, provenance and scope
''')
table(['Component','Verified state'],[
['Inference','25,600 trajectories; 128 cells; exactly 200 unique cases per cell'],['Source shards','192 results_final.json files, including both 4B and Gemma extensions'],['Pairing','Identical problem populations and graph structures across models, conditions and histories within task/difficulty'],['Independent problem units','800 distinct graph structures in the full data; 80 in the judged sample'],['Primary judging','2,560 judgments; 128 cells × 20 paired cases'],['Fresh judge extraction','0 validation errors; 0 null rubric scores; 7 semantic warning flags'],['Reliability repeats','0/246 selected repeats; the hash-threshold 10% rule produces 246, not exactly 256'],['Judge provenance','claude-opus-4-6-thinking; one rubric hash and one schema hash; AGY versions 1.2.2–1.2.7'],['Source linkage','Every sampled source hash, trajectory index and extracted objective metric checked against the current source'],['Legacy markers','20 early judgments lack attempt_status.json, but retain judgment and provenance'],['Human calibration','No completed human-annotation/calibration report found in inspected analysis artifacts']])
add('''The organized `by_cell` tree is a copied analysis view of `confirmatory` and `confirmatory_extensions`. This audit reads that view, records its hashes and checks the judge linkage; it does not independently compare every copy with remote cluster storage. Source files and derived tables are listed in `source_manifest.json`.

Older `CELL_PERFORMANCE_RESULTS.md` and `TOKEN_BUDGET_CONTEXT_ANALYSIS.md` cover 96 cells / three models. They are historical partial reports, not the current four-model overview. The existing hypothesis-convergence table reports objective outcomes for the judged sample, not for all 25,600 trajectories. Those numbers must not be mixed with full-data results. The previous SSR–PSR analysis does cover all four models; its point estimates agree with this fresh audit.

''')
add((P/'METRIC_DEFINITIONS.md').read_text().rstrip())
add('''
## 4. Full-data behavioral results

Each condition contributes 6,400 trajectories, equally weighted across the four models, tasks, difficulties and histories.
''')
table(['Condition','Coverage','Prefix score','Strict traversal success','Valid moves','Zero-error success'],[[r['condition'],pct(r['completion']),pct(r['traversal_correctness']),pct(r['strict_success']),pct(r['valid_move_rate']),pct(next(z['zero_error_success'] for z in su['zero_error_success'] if z['condition']==r['condition']))] for r in s['full']['condition']])
add('''SSR has the largest overall coverage and strict-success rates. SRVC is better than PSR on prefix and strict success but worse on coverage; a single universal ranking would hide this distinction. Of trajectories counted as strict successes, 229 RAW, 322 PSR, 412 SSR and 945 SRVC trajectories contain recoverable invalid or format errors. This particularly affects how SRVC is described.

### Paired effects and uncertainty

Differences below are percentage points with exploratory 95% percentile intervals. Each contrast contains 6,400 matched pairs, but only 800 distinct graph clusters. We resample exact graph structures within difficulty, carrying repeated model/history observations together: 5,000 resamples, seed 20260921. These are conditional on the tested models, prompts and runs. They do not capture run-to-run variation or justify multiplicity-adjusted significance claims. The graph populations happen to total 800 distinct structures, so 25,600 trajectories are not 25,600 independent test problems.
''')
table(['Contrast','Coverage Δ [95% interval]','Prefix Δ','Strict success Δ'],[[r['contrast']]+[ci(r['metrics'][m]) for m in ['completion','traversal_correctness','strict_success']] for r in s['full']['contrasts'] if r['task']=='all'])
add('''### Task is the central moderator
''')
table(['Task','Condition','Coverage','Prefix score','Strict success'],[[r['task'].upper(),r['condition'],pct(r['completion']),pct(r['traversal_correctness']),pct(r['strict_success'])] for r in s['full']['task_condition']])
add('''DFS improves sharply: SSR raises strict success from 14.88% to 70.00%. BFS remains difficult: all four conditions stay below 3% strict success, even though SSR achieves 24.53% coverage and 96.09% valid moves. Successful exploration and correct BFS execution are plainly different outcomes.

SSR versus PSR improves DFS coverage by 6.34 points and strict success by 11.88 points, but BFS coverage by only 0.03 points and strict success by 0.56 points. Supplying a DFS stack while withholding a BFS queue is consistent with this asymmetry. Task differences, graph populations and prompts also differ, so this is not an isolated causal test of stack versus queue support.

### Model heterogeneity
''')
add('Normal and hard strata both retain the aggregate ordering in strict success. Hard graphs lower absolute performance; difficulty also changes graph properties, so this is not a pure horizon-length effect.\n')
table(['Difficulty','Condition','Coverage','Prefix','Strict success'],[[r['difficulty'],r['condition'],pct(r['completion']),pct(r['traversal_correctness']),pct(r['strict_success'])] for r in s['full']['difficulty_condition']])
table(['Model','Condition','Coverage','Prefix','Strict success'],[[r['model'],r['condition'],pct(r['completion']),pct(r['traversal_correctness']),pct(r['strict_success'])] for r in s['full']['model_condition']])
add('''Qwen3.5-2B shows the largest SSR–PSR strict-success improvement (+13.06 points). Gemma's corresponding gain is only +0.50 points. SRVC exceeds SSR for Qwen3-1.7B on strict success (16.88% versus 13.81%), despite its aggregate disadvantage. These are model-specific observations, not evidence of a monotonic parameter-count effect or of training specialization. Checkpoint identities are preserved in `long_horizon_results/MODEL_PROVENANCE.json`; the results alone do not establish a specialization mechanism.

### History policy

Retain minus clear, full-data paired effects in percentage points:
''')
table(['Condition','Coverage Δ [95% interval]','Prefix Δ','Strict success Δ'],[[r['condition']]+[ci(r['metrics'][m]) for m in ['completion','traversal_correctness','strict_success']] for r in s['full']['history']])
add('''RAW has no injected state to retain, so its two histories function as repeated controls. Its small differences must not be interpreted as an injection-retention effect. Relative to that RAW control difference, the retention effect on coverage is:
''')
table(['Condition','Retention interaction versus RAW, coverage points'],[[r['condition_minus_raw'],ci(r['metrics']['completion'])] for r in su['history_interactions']])
add('''Retained reminders have a substantial coverage benefit in PSR and SSR. SRVC has no comparable coverage gain, but does show a positive strict-success difference; “history does not matter for SRVC” would be too broad. Post-treatment trace length and state-report behavior do not isolate why history matters.

## 5. LLM judgments: convergence and limits

Each condition has 640 judged trajectories. Scores are ordinal 1–5 ratings; means and the equal-weight four-score composite are descriptive summaries, not a validated continuous psychological scale. Keep state tracking and algorithmic coherence visible instead of reporting only the composite.
''')
table(['Condition','State tracking','Algorithm/action','History/feedback','Visible response','Composite'],[[r['condition']]+[f'{r[m]:.3f}' for m in ['state_tracking_quality','algorithmic_reasoning_action_coherence','history_feedback_use','visible_response_quality','judge_score_mean']] for r in s['judge']['condition']])
table(['Contrast','Composite Δ [graph-cluster 95% interval]'],[[r['contrast'],ci(r['metrics']['judge_score_mean'],1)] for r in s['judge']['contrasts'] if r['task']=='all'])
add('''The SSR–PSR composite difference is +0.381 in DFS and −0.016 in BFS. This reinforces the task-specific behavioral interpretation rather than a general structure advantage. SRVC's lower score also includes visible-report and correction-following problems, so it is not a pure measure of traversal reasoning.

The composite correlates with prefix score at r=0.813 overall, r=0.700 within BFS and r=0.771 within DFS. Algorithmic coherence has the strongest overall association (r=0.857). These are descriptive pooled correlations with repeated problem observations, not independent-sample significance tests. Condition/model labels and aggregate scores are withheld, but the actual prompt formatting and SRVC tags remain visible. The judge sees actions and authoritative reference facts even though aggregate outcome scores are withheld; correlation is therefore convergent evidence, not independent proof of evaluator validity.

There are 25 complete-coverage trajectories scoring at most 2/5, and 15 trajectories scoring at least 4/5 without strict traversal success. No trajectory scoring at least 4 is coverage-incomplete. This is largely compatible with the difference between coverage, algorithm correctness and graded process quality; disagreement is not automatically judge error.

### Dominant failure labels
''')
table(['Condition','State loss','Mixed','No dominant failure','Algorithm deviation'],[[c]+[f"{s['failure_labels'][c].get(x,0)}/640 ({100*s['failure_labels'][c].get(x,0)/640:.1f}%)" for x in ['state_loss','mixed','none','algorithm_deviation']] for c in ['RAW','PSR','SSR','SRVC']])
add('''State loss is the most common single RAW label (60.6%). SSR has the largest no-dominant-failure rate (30.8%). But SSR has more state-loss labels than PSR (44.8% versus 40.9%), while mixed labels fall. The mutually exclusive classification cannot measure the incidence of every underlying failure. There are no `history_misuse` dominant labels in the extracted campaign; that does not prove history misuse is absent.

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
''')
c=cor['counts']['all']
table(['Audit quantity','Count'],[['SRVC trajectories with at least one conflicting temporal value',f"{c['affected_trajectories']}/6400 ({100*c['affected_trajectories']/6400:.2f}%)"],['Recorded requests with any correction',f"{c['correction_requests']}/{c['requests']}"],['Requests with old/current node or visited-set mismatch',f"{c['any_conflicts']} ({100*c['any_conflicts']/c['requests']:.2f}% of recorded requests)"],['Current-node conflicts',c['current_conflicts']],['Conflicting corrected node equals previous prompt current node',f"{c['conflict_old_matches_previous_current']}/{c['current_conflicts']}"],['Reply explicitly reports the old corrected node',f"{c['conflict_reply_reports_older_current']}/{c['current_conflicts']} ({100*c['conflict_reply_reports_older_current']/c['current_conflicts']:.2f}%)"],['Reply explicitly reports the current STATE node',f"{c['conflict_reply_reports_current']}/{c['current_conflicts']}"]])
add('''These counts use a deterministic comparison of values in actual served prompts. “Conflict” means different temporal references presented together; it does not mean the verifier compared the previous report against the wrong timestamp. Reply extraction uses the first complete MY_STATE block, so duplicated blocks and omitted reports limit the reply percentages. Repeated requests within a trajectory are dependent. Exposure is endogenous: errors trigger corrections, so affected-versus-unaffected outcome differences would not identify causal harm.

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
''')
table(['Model','Requests','4K requests','Trajectories touching 4K','Near-context requests','Recorded context-exhaustion events','Maximum total context'],[[r['model'],f"{r['requests']:,}",f"{r['cap_requests']:,}",f"{r['cap_trajectories']:,}/6400",r['near_context_requests'],r['context_exhaustions'],f"{r['max_context']:,}"] for r in s['tokens']])
add('''Qwen3.5-2B contacts the completion cap in 42.20% of trajectories; Qwen3.5-4B in 16.77%. Qwen3-1.7B and Gemma each have only one cap-contact trajectory. Thus neither completion caps nor context exhaustion explain failures across all models. The requests omit finish_reason, so cap contact is not proven length termination. Recorded context-exhaustion events are a different measure from near-capacity successful requests. Token counts, path length and visible verbosity are outcomes as well as possible contributors; they are not controlled mediators.

## 9. Claims to carry into the paper
''')
table(['Claim','Assessment'],[['External state support improves observed traversal outcomes','Strong descriptive behavioral evidence across the complete paired dataset; effect magnitude is task/model dependent'],['SSR is better than PSR on average','Supported; focus on DFS and heterogeneity, not universal superiority or isolated formatting causality'],['Retaining injected reminders helps','Supported for PSR/SSR coverage; specify that other conversational history remains'],['BFS remains a bottleneck','Strong; very low strict success despite high move validity and better coverage'],['State loss is the principal internal cause','Too strong; it is the most common RAW judge label, with concrete trace examples, not a causal decomposition'],['Verification itself is harmful','Not established; SRVC bundles reporting, instruction tension and temporally ambiguous feedback'],['LLM scores validate the mechanism','Too strong; scores converge with outcomes but share action/reference evidence, lack repeats and human calibration'],['More parameters yield better state maintenance','Not identified by these four model checkpoints'],['Current findings are confirmatory because folders say confirmatory','Not justified; analysis/hypothesis timing determines confirmatory status'],['All evaluation work is finished','Primary inference and judging yes; repeat reliability and human validation remain']])
add('''## 10. Recommended paper structure and remaining decisions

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
''')
(P/'RESEARCH_STATE.md').write_text('\n'.join(lines)+'\n')
print('Wrote RESEARCH_STATE.md')
