# Token-Budget and Context-Pressure Analysis
## Purpose

This report checks how the two inference limits operated in the completed
confirmatory trajectories:

- The vLLM server's `max_model_len: 32768` limits the combined prompt and
  completion context accepted by the engine.
- The client-side `max_new_tokens: 4096` limits a single model completion.
- `thinking_token_budget: 2048` is a reasoning allowance inside that
  completion; it does not replace either outer limit.

Consequently, the effective completion allowance is approximately
`min(4096, 32768 - prompt_tokens)`. The 32K server setting does **not** permit a
32K response when the client requests at most 4K new tokens.

## Data and interpretation

The statistics below were calculated from
`history.request_history[].usage` in the locally copied `results_final.json`
files. They cover 200 disjoint trajectories per cell: the original indices
0--99 and the verified extensions 100--199. Each model therefore contributes
6,400 trajectories across 32 cells.

`4K` means a recorded completion length of exactly 4,096 tokens. Because the
current records do not persist `finish_reason`, this is called **completion-cap
contact**, not proven truncation. It is strong evidence that the client ceiling
was binding, but a future run should retain `finish_reason` to distinguish
length termination conclusively. `Near 32K` means prompt plus completion was at
least 95% of the 32,768-token server context.

## Model-level result

| Model | Trajectories | Turns | Mean prompt | P95 prompt | Max prompt | Mean completion | P95 completion | 4K turns | Trajectories touching 4K | Near-32K turns | Largest total context |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 6,400 | 143,704 | 857 | 2,092 | 5,743 | 953 | 2,057 | 1 (0.00%) | 1 (0.0%) | 0 | 6,840 (20.9%) |
| Qwen3.5-2B | 6,400 | 123,946 | 1,892 | 5,659 | 28,665 | 1,710 | 4,096 | 7,255 (5.85%) | 2,701 (42.2%) | 95 | 32,672 (99.7%) |
| Qwen3.5-4B | 6,400 | 132,006 | 1,420 | 4,489 | 27,859 | 1,203 | 2,163 | 1,606 (1.22%) | 1,073 (16.8%) | 4 | 31,719 (96.8%) |

The result is model-specific, not a generic consequence of long-horizon
interaction. Qwen3-1.7B stayed far from both outer limits. Qwen3.5-2B was
strongly completion-cap exposed and occasionally nearly exhausted the server
context. Qwen3.5-4B occupied the middle: cap contact was concentrated in
particular cells, especially state-report verification and correction (legacy
machine ID `vi`).

## Every experimental cell

Each entry has the form `cap-turn percentage / maximum total-context
percentage`. `C` is `clear_injection`; `R` is `retain`. This compact layout
shows all 96 model-by-cell combinations while keeping the history comparison
adjacent.

### Qwen3-1.7B

| Task | Difficulty | Condition | C: cap / context | R: cap / context |
|---|---|---|---:|---:|
| BFS | Normal | RAW | 0.00% / 8.6% | 0.00% / 8.8% |
| BFS | Normal | Recency repeat | 0.00% / 8.8% | 0.00% / 11.4% |
| BFS | Normal | Registry | 0.03% / 14.4% | 0.00% / 10.8% |
| BFS | Normal | SRVC (`vi`) | 0.00% / 11.1% | 0.00% / 14.9% |
| BFS | Hard | RAW | 0.00% / 9.8% | 0.00% / 9.6% |
| BFS | Hard | Recency repeat | 0.00% / 9.6% | 0.00% / 14.5% |
| BFS | Hard | Registry | 0.00% / 9.8% | 0.00% / 14.1% |
| BFS | Hard | SRVC (`vi`) | 0.00% / 12.9% | 0.00% / 18.6% |
| DFS | Normal | RAW | 0.00% / 10.2% | 0.00% / 10.1% |
| DFS | Normal | Recency repeat | 0.00% / 9.9% | 0.00% / 12.9% |
| DFS | Normal | Registry | 0.00% / 9.6% | 0.00% / 12.1% |
| DFS | Normal | SRVC (`vi`) | 0.00% / 10.6% | 0.00% / 15.8% |
| DFS | Hard | RAW | 0.00% / 11.9% | 0.00% / 11.3% |
| DFS | Hard | Recency repeat | 0.00% / 11.0% | 0.00% / 18.2% |
| DFS | Hard | Registry | 0.00% / 10.7% | 0.00% / 18.1% |
| DFS | Hard | SRVC (`vi`) | 0.00% / 14.5% | 0.00% / 20.9% |

Interpretation: neither the 4K completion limit nor the 32K context limit is a
plausible general explanation for this model's task failures. Retaining
injected state predictably enlarges context in the non-RAW conditions, but the
largest observed request used only 20.9% of server capacity.

### Qwen3.5-2B

| Task | Difficulty | Condition | C: cap / context | R: cap / context |
|---|---|---|---:|---:|
| BFS | Normal | RAW | 14.66% / 95.6% | 14.33% / 55.2% |
| BFS | Normal | Recency repeat | 7.18% / 95.8% | 11.86% / 99.4% |
| BFS | Normal | Registry | 3.33% / 54.0% | 3.29% / 97.0% |
| BFS | Normal | SRVC (`vi`) | 14.44% / 98.0% | 8.81% / 98.2% |
| BFS | Hard | RAW | 9.94% / 96.8% | 9.13% / 95.6% |
| BFS | Hard | Recency repeat | 6.20% / 95.7% | 10.54% / 99.6% |
| BFS | Hard | Registry | 3.58% / 99.7% | 3.24% / 99.5% |
| BFS | Hard | SRVC (`vi`) | 7.37% / 99.1% | 5.66% / 98.8% |
| DFS | Normal | RAW | 3.50% / 45.4% | 3.58% / 41.4% |
| DFS | Normal | Recency repeat | 2.30% / 40.3% | 7.62% / 87.0% |
| DFS | Normal | Registry | 1.80% / 33.3% | 1.44% / 54.0% |
| DFS | Normal | SRVC (`vi`) | 6.36% / 83.6% | 3.65% / 51.7% |
| DFS | Hard | RAW | 4.83% / 72.3% | 3.52% / 34.1% |
| DFS | Hard | Recency repeat | 1.74% / 97.9% | 6.10% / 77.1% |
| DFS | Hard | Registry | 1.02% / 40.7% | 0.76% / 47.4% |
| DFS | Hard | SRVC (`vi`) | 4.31% / 95.8% | 3.33% / 74.6% |

Interpretation: this model is the clearest stress case. Every cell has cap
contact; 42.2% of its trajectories touch the 4K ceiling at least once. BFS is
more exposed than DFS, and Registry is generally less generation-heavy than
RAW, Recency Repeat, or SRVC. The direction of the retain/clear contrast is not
uniform, so history policy should not be reduced to a simple token-length
effect.

### Qwen3.5-4B

| Task | Difficulty | Condition | C: cap / context | R: cap / context |
|---|---|---|---:|---:|
| BFS | Normal | RAW | 1.84% / 24.3% | 1.75% / 27.3% |
| BFS | Normal | Recency repeat | 1.13% / 23.3% | 2.61% / 29.3% |
| BFS | Normal | Registry | 0.44% / 21.2% | 0.46% / 35.7% |
| BFS | Normal | SRVC (`vi`) | 5.59% / 96.8% | 4.81% / 92.5% |
| BFS | Hard | RAW | 1.14% / 92.5% | 1.21% / 57.8% |
| BFS | Hard | Recency repeat | 1.07% / 28.5% | 1.46% / 28.0% |
| BFS | Hard | Registry | 0.11% / 23.3% | 0.43% / 43.7% |
| BFS | Hard | SRVC (`vi`) | 2.90% / 66.0% | 2.93% / 71.0% |
| DFS | Normal | RAW | 0.31% / 16.3% | 0.57% / 16.1% |
| DFS | Normal | Recency repeat | 0.57% / 20.6% | 0.28% / 16.5% |
| DFS | Normal | Registry | 0.09% / 14.1% | 0.00% / 9.2% |
| DFS | Normal | SRVC (`vi`) | 2.29% / 29.4% | 2.46% / 45.8% |
| DFS | Hard | RAW | 0.24% / 17.7% | 0.32% / 24.0% |
| DFS | Hard | Recency repeat | 0.15% / 15.3% | 0.22% / 18.7% |
| DFS | Hard | Registry | 0.02% / 14.8% | 0.03% / 18.2% |
| DFS | Hard | SRVC (`vi`) | 1.07% / 34.2% | 1.22% / 48.9% |

Interpretation: Qwen3.5-4B is less ceiling-sensitive than Qwen3.5-2B, but SRVC
consistently produces the highest cap-contact rates. The most exposed cell is
BFS/Normal/SRVC/Clear at 5.59% of turns. A few very long prompts cause the high
maximum-context values; these maxima should not be mistaken for typical use,
because the model-wide P95 prompt is only 4,489 tokens.

## Paper-facing finding

The serving and generation limits were complementary rather than conflicting:
the 32K server window admitted long accumulated histories, while the 4K client
ceiling bounded each new response. Their empirical effect was strongly
model- and intervention-dependent. Qwen3-1.7B operated comfortably within both
limits, Qwen3.5-4B showed selective pressure concentrated in SRVC, and
Qwen3.5-2B frequently contacted the completion ceiling and occasionally nearly
filled the server context. Therefore, outcome differences must be analyzed
jointly with token-budget exposure; otherwise apparent reasoning failures in
the 2B model may be partly confounded by unusually long generations or
near-context-limit histories.

This is a diagnostic association, not yet a causal conclusion. A paper should
not claim that cap contact caused failure until task outcomes and reasoning
quality are compared between matched capped and uncapped trajectories.

## Required follow-up analysis

1. Compare completion, traversal correctness, invalid actions, and recovery
   between cap-contact and non-contact trajectories within each cell.
2. Locate the first cap-contact turn and test whether the first behavioral
   deviation precedes or follows it.
3. Perform paired retain-versus-clear comparisons on the same dataset indices;
   do not infer a history effect from unpaired averages.
4. Use the LLM judge on full turn sequences, but provide cap-contact and context
   occupancy as metadata so the judge's reasoning-quality scores can be
   stratified.
5. Persist `finish_reason`, prompt tokens, reasoning tokens where exposed,
   visible-output tokens, and completion tokens separately in future runs.
6. Gemma's complete results are now available locally, but this report remains
   explicitly scoped to the Qwen runs until the same token-accounting analysis
   is recomputed for Gemma.
