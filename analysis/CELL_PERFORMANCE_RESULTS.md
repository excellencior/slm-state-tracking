# Confirmatory per-cell performance results

This report is calculated from the trajectory-level `objective` records under `long_horizon_results/confirmatory/`. The disjoint Qwen3.5-4B `0:100` and `100:200` selections are combined before recomputing the metrics.

Integrity check: **96/96 expected cells**, each with **200 unique trajectories**; no duplicate `dataset_index` occurred within any merged cell.

Metrics are percentages except **Rounds**. **Success** is `failure_none`, the strictest outcome. **Trav.** is traversal correctness, **Valid** is valid-move rate, and **Recovery** is recovery rate. SSV retains the frozen artifact ID `vi`.

**Compatibility note:** older AQA result folders report `mean_acc`, which is
step-level traversal correctness rather than whole-trajectory success. It must
be compared with **Trav.**, not **Success**, in this report. For example,
`AQA-Bench/results/qwen3_17b_20260824_024927` reports 11.75% BFS `mean_acc`, but
none of its 30 BFS trajectories achieved both perfect algorithm adherence and
complete graph coverage; its strict success count is therefore also 0/30.

## Qwen3-1.7B

### BFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 6.9% | 99.4% | 4.0% | 19.98 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 6.6% | 99.1% | 3.2% | 19.95 |
| Recency Repeat | `retain` | 200 | 0.0% | 1.5% | 9.5% | 97.4% | 3.0% | 19.46 |
| Recency Repeat | `clear_injection` | 200 | 0.0% | 0.5% | 9.1% | 97.5% | 2.0% | 19.56 |
| Registry | `retain` | 200 | 0.0% | 0.0% | 9.4% | 97.0% | 1.2% | 19.38 |
| Registry | `clear_injection` | 200 | 0.0% | 0.0% | 9.4% | 95.0% | 3.6% | 19.14 |
| SSV (`vi`) | `retain` | 200 | 0.0% | 1.5% | 8.3% | 97.0% | 2.0% | 19.39 |
| SSV (`vi`) | `clear_injection` | 200 | 0.0% | 0.5% | 8.1% | 98.8% | 0.5% | 19.73 |

### BFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 4.4% | 99.5% | 0.4% | 29.84 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 4.1% | 100.0% | 0.0% | 30.00 |
| Recency Repeat | `retain` | 200 | 0.0% | 0.0% | 6.1% | 96.5% | 2.8% | 28.57 |
| Recency Repeat | `clear_injection` | 200 | 0.0% | 0.0% | 6.0% | 97.7% | 1.0% | 29.02 |
| Registry | `retain` | 200 | 0.0% | 0.0% | 6.0% | 98.8% | 0.2% | 29.42 |
| Registry | `clear_injection` | 200 | 0.0% | 0.0% | 7.2% | 95.4% | 2.5% | 28.09 |
| SSV (`vi`) | `retain` | 200 | 0.0% | 0.0% | 6.3% | 95.5% | 4.7% | 28.29 |
| SSV (`vi`) | `clear_injection` | 200 | 0.0% | 0.0% | 5.7% | 98.4% | 0.5% | 29.34 |

### DFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 2.0% | 14.5% | 37.2% | 66.2% | 78.7% | 20.27 |
| Raw | `clear_injection` | 200 | 2.0% | 13.0% | 35.0% | 67.2% | 80.3% | 20.77 |
| Recency Repeat | `retain` | 200 | 37.0% | 73.5% | 68.2% | 82.5% | 82.4% | 16.14 |
| Recency Repeat | `clear_injection` | 200 | 16.0% | 39.5% | 47.3% | 87.9% | 63.5% | 17.49 |
| Registry | `retain` | 200 | 61.5% | 80.0% | 83.6% | 86.8% | 59.5% | 12.87 |
| Registry | `clear_injection` | 200 | 16.5% | 43.0% | 52.1% | 86.0% | 47.6% | 16.44 |
| SSV (`vi`) | `retain` | 200 | 49.5% | 68.5% | 79.1% | 73.1% | 67.8% | 12.79 |
| SSV (`vi`) | `clear_injection` | 200 | 50.0% | 71.5% | 80.3% | 80.5% | 63.8% | 13.13 |

### DFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 33.3% | 62.4% | 71.6% | 25.02 |
| Raw | `clear_injection` | 200 | 0.0% | 1.5% | 30.9% | 65.7% | 72.8% | 26.18 |
| Recency Repeat | `retain` | 200 | 5.5% | 33.5% | 49.2% | 81.1% | 83.9% | 28.29 |
| Recency Repeat | `clear_injection` | 200 | 2.0% | 13.5% | 38.3% | 83.5% | 74.6% | 27.84 |
| Registry | `retain` | 200 | 30.5% | 63.5% | 72.7% | 85.3% | 67.3% | 22.48 |
| Registry | `clear_injection` | 200 | 2.0% | 15.5% | 44.7% | 81.4% | 56.0% | 25.69 |
| SSV (`vi`) | `retain` | 200 | 23.0% | 44.5% | 73.4% | 75.3% | 66.3% | 21.34 |
| SSV (`vi`) | `clear_injection` | 200 | 12.5% | 29.5% | 65.7% | 76.6% | 62.2% | 22.59 |

## Qwen3.5-2B

### BFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 8.1% | 64.6% | 29.0% | 14.90 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 5.9% | 63.9% | 34.0% | 14.97 |
| Recency Repeat | `retain` | 200 | 0.5% | 1.5% | 15.1% | 78.9% | 35.4% | 17.16 |
| Recency Repeat | `clear_injection` | 200 | 0.5% | 2.0% | 11.4% | 85.6% | 24.2% | 18.04 |
| Registry | `retain` | 200 | 2.0% | 7.0% | 17.4% | 92.9% | 14.0% | 18.57 |
| Registry | `clear_injection` | 200 | 1.0% | 1.5% | 14.1% | 94.5% | 9.8% | 19.23 |
| SSV (`vi`) | `retain` | 200 | 0.0% | 2.0% | 13.2% | 88.2% | 23.4% | 18.02 |
| SSV (`vi`) | `clear_injection` | 200 | 0.0% | 0.0% | 14.8% | 86.4% | 29.5% | 17.90 |

### BFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 4.6% | 69.6% | 33.1% | 22.73 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 4.5% | 67.1% | 28.0% | 21.84 |
| Recency Repeat | `retain` | 200 | 0.5% | 2.0% | 9.4% | 78.2% | 34.6% | 24.16 |
| Recency Repeat | `clear_injection` | 200 | 0.0% | 0.0% | 7.8% | 83.5% | 25.1% | 25.43 |
| Registry | `retain` | 200 | 1.0% | 1.0% | 10.5% | 91.0% | 13.2% | 27.02 |
| Registry | `clear_injection` | 200 | 0.0% | 0.5% | 9.1% | 90.5% | 10.7% | 26.82 |
| SSV (`vi`) | `retain` | 200 | 0.0% | 0.0% | 11.2% | 88.1% | 24.7% | 26.16 |
| SSV (`vi`) | `clear_injection` | 200 | 0.0% | 0.0% | 11.6% | 89.2% | 30.9% | 26.50 |

### DFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 3.0% | 4.0% | 49.6% | 55.0% | 55.3% | 16.50 |
| Raw | `clear_injection` | 200 | 1.5% | 3.0% | 43.9% | 55.1% | 61.0% | 17.55 |
| Recency Repeat | `retain` | 200 | 61.0% | 79.0% | 82.6% | 83.8% | 47.0% | 12.20 |
| Recency Repeat | `clear_injection` | 200 | 54.5% | 72.0% | 78.6% | 91.0% | 27.9% | 13.29 |
| Registry | `retain` | 200 | 90.5% | 94.0% | 95.7% | 94.7% | 22.5% | 11.12 |
| Registry | `clear_injection` | 200 | 73.0% | 76.0% | 90.3% | 89.7% | 16.0% | 11.68 |
| SSV (`vi`) | `retain` | 200 | 61.0% | 84.0% | 76.4% | 86.3% | 58.9% | 13.30 |
| SSV (`vi`) | `clear_injection` | 200 | 34.0% | 60.5% | 66.6% | 77.4% | 49.0% | 12.97 |

### DFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.0% | 0.0% | 43.5% | 52.5% | 54.3% | 18.16 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 43.2% | 52.0% | 57.7% | 19.03 |
| Recency Repeat | `retain` | 200 | 34.0% | 54.0% | 74.9% | 77.6% | 66.1% | 22.23 |
| Recency Repeat | `clear_injection` | 200 | 22.0% | 44.0% | 64.3% | 86.7% | 40.9% | 23.25 |
| Registry | `retain` | 200 | 67.0% | 72.0% | 87.8% | 91.2% | 46.1% | 22.34 |
| Registry | `clear_injection` | 200 | 43.0% | 49.0% | 83.4% | 84.5% | 36.4% | 21.05 |
| SSV (`vi`) | `retain` | 200 | 45.5% | 62.5% | 74.3% | 84.8% | 70.3% | 23.09 |
| SSV (`vi`) | `clear_injection` | 200 | 18.0% | 42.5% | 55.7% | 79.8% | 64.4% | 22.75 |

## Qwen3.5-4B

### BFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 2.0% | 13.0% | 24.8% | 99.2% | 14.0% | 19.71 |
| Raw | `clear_injection` | 200 | 1.5% | 9.0% | 23.3% | 99.3% | 13.5% | 19.81 |
| Recency Repeat | `retain` | 200 | 8.5% | 79.0% | 37.9% | 97.8% | 21.0% | 16.64 |
| Recency Repeat | `clear_injection` | 200 | 4.5% | 31.0% | 30.2% | 99.1% | 10.2% | 18.98 |
| Registry | `retain` | 200 | 10.0% | 74.0% | 38.4% | 99.4% | 6.0% | 16.34 |
| Registry | `clear_injection` | 200 | 0.5% | 25.0% | 19.3% | 97.9% | 14.9% | 19.40 |
| SSV (`vi`) | `retain` | 200 | 16.0% | 40.0% | 28.3% | 93.6% | 17.2% | 17.25 |
| SSV (`vi`) | `clear_injection` | 200 | 11.0% | 44.0% | 25.8% | 93.4% | 17.6% | 17.18 |

### BFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 0.5% | 1.0% | 13.8% | 99.3% | 18.0% | 30.16 |
| Raw | `clear_injection` | 200 | 0.0% | 0.0% | 13.3% | 99.5% | 14.0% | 30.14 |
| Recency Repeat | `retain` | 200 | 0.5% | 34.0% | 19.0% | 97.5% | 36.4% | 29.50 |
| Recency Repeat | `clear_injection` | 200 | 0.0% | 2.5% | 14.9% | 98.8% | 22.3% | 30.28 |
| Registry | `retain` | 200 | 0.5% | 32.0% | 19.7% | 97.4% | 18.3% | 28.82 |
| Registry | `clear_injection` | 200 | 0.0% | 1.0% | 11.3% | 97.2% | 31.5% | 30.61 |
| SSV (`vi`) | `retain` | 200 | 8.0% | 29.5% | 18.7% | 93.2% | 23.2% | 26.63 |
| SSV (`vi`) | `clear_injection` | 200 | 9.5% | 35.0% | 22.3% | 93.7% | 19.8% | 26.69 |

### DFS - Normal

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 38.5% | 57.0% | 70.6% | 79.2% | 73.9% | 15.89 |
| Raw | `clear_injection` | 200 | 36.0% | 55.5% | 70.5% | 78.5% | 78.9% | 16.10 |
| Recency Repeat | `retain` | 200 | 99.0% | 100.0% | 99.5% | 99.6% | 4.5% | 10.85 |
| Recency Repeat | `clear_injection` | 200 | 86.0% | 97.0% | 93.3% | 99.1% | 11.0% | 11.46 |
| Registry | `retain` | 200 | 100.0% | 100.0% | 100.0% | 99.9% | 1.0% | 10.72 |
| Registry | `clear_injection` | 200 | 85.5% | 97.5% | 93.5% | 99.5% | 6.0% | 11.30 |
| SSV (`vi`) | `retain` | 200 | 82.0% | 84.5% | 94.7% | 79.8% | 81.3% | 12.38 |
| SSV (`vi`) | `clear_injection` | 200 | 86.5% | 92.5% | 94.4% | 88.2% | 70.2% | 11.79 |

### DFS - Hard

| Condition | History | N | Success | Completion | Trav. | Valid | Recovery | Rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | `retain` | 200 | 5.0% | 15.5% | 52.1% | 74.8% | 77.4% | 26.64 |
| Raw | `clear_injection` | 200 | 6.0% | 16.0% | 51.3% | 76.4% | 79.0% | 27.44 |
| Recency Repeat | `retain` | 200 | 95.5% | 100.0% | 98.2% | 99.0% | 16.0% | 20.22 |
| Recency Repeat | `clear_injection` | 200 | 37.5% | 75.0% | 70.4% | 98.3% | 21.8% | 23.94 |
| Registry | `retain` | 200 | 100.0% | 100.0% | 100.0% | 99.8% | 4.0% | 19.94 |
| Registry | `clear_injection` | 200 | 75.5% | 93.0% | 89.5% | 99.2% | 12.5% | 21.32 |
| SSV (`vi`) | `retain` | 200 | 72.5% | 75.0% | 94.4% | 78.0% | 82.1% | 21.29 |
| SSV (`vi`) | `clear_injection` | 200 | 77.5% | 82.5% | 92.7% | 88.0% | 66.0% | 20.62 |

## Interpretation cautions

- Completion does not guarantee BFS/DFS correctness; use strict success and traversal correctness as the principal outcomes.
- Compare conditions on paired `dataset_index` values, not only their raw means.
- Recovery is conditional on observed error streaks and can be unstable when a cell has few errors.
- Raw retain and Raw clear-injection are repeated controls because Raw contains no injected state to clear.
- These are descriptive estimates. Confidence intervals and paired statistical tests remain to be calculated before publication claims.
