# Selected-seed reversal comparison

## Observed patterns

This descriptive comparison uses only the existing `trace.csv` and `episodes.csv` for traffic seeds 701, 707, and 718; no simulation or training was run. The figure shows the 5-second trace samples from t=600 to 1350. The north-serving phase is `NS_green`. The demand switch is at t=900, and the horizontal reference is a north queue of two vehicles.

Across traffic seeds 701, 707, and 718, DQN seed 11 had queues of 11, 21, 4 vehicles at t=900, longest sampled no-`NS_green` gaps of 65, 65, 65 s, and 4, 4, 4 above-2 excursions. DQN seed 22 had switch queues of 0, 2, 3, gaps of 30, 30, 30 s, and 0, 1, 1 excursions. Queue-actuated control had switch queues of 0, 0, 0, gaps of 60, 65, 45 s, and 0, 0, 2 excursions. In seed order 701, 707, 718, DQN seed 11 had at least two separate above-threshold runs in all three windows; DQN seed 22 did so in none; actuated did so only for seed 718.

The excursion count uses sampled queue values strictly after t=900; "repeatedly" means at least two separate above-threshold runs in the plotted window. The no-green gap is the count of consecutive non-`NS_green` samples multiplied by five seconds. It is a sampling-based estimate, not a continuously observed phase duration.

| Traffic seed | Policy | Queue at t=900 (veh) | Longest no-NS-green sampled gap (s) | Above-2 excursions, t=900 to 1350 | Recovery duration (s) | Recovery time (t=900 + duration) |
|---:|---|---:|---:|---:|---:|---:|
| 701 | DQN seed 11 | 11 | 65 | 4 | 418 | 1318 |
| 701 | DQN seed 22 | 0 | 30 | 0 | 60 | 960 |
| 701 | Queue-actuated | 0 | 60 | 0 | 60 | 960 |
| 707 | DQN seed 11 | 21 | 65 | 4 | 401 | 1301 |
| 707 | DQN seed 22 | 2 | 30 | 1 | 100 | 1000 |
| 707 | Queue-actuated | 0 | 65 | 0 | 89 | 989 |
| 718 | DQN seed 11 | 4 | 65 | 4 | 350 | 1250 |
| 718 | DQN seed 22 | 3 | 30 | 1 | 102 | 1002 |
| 718 | Queue-actuated | 0 | 45 | 2 | 106 | 1006 |

Recovery markers use each run's recorded `north_recovery_seconds` from `episodes.csv`, added to t=900. In the selected runs, DQN seed 11 records recovery at t=1318, 1301, and 1250 for traffic seeds 701, 707, and 718 respectively; DQN seed 22 at t=960, 1000, and 1002; and queue-actuated at t=960, 989, and 1006.

## Causal hypotheses (not established)

DQN seed 11's gaps were longer than DQN seed 22's in all three selected runs, alongside repeated above-threshold queue excursions. This is compatible with delayed or less frequent north-serving green contributing to sustained queues. These traces alone do not establish that mechanism: the queue is already elevated at the switch in some runs, and phase choices, incoming demand, prior queue state, and policy behavior change together. The three selected traffic seeds are descriptive examples, not a causal or population-level estimate.

## Files

- Figure: `selected_seeds_queues_phases.png`
- Row-level comparison: `selected_seeds_comparison.csv`
- Analysis script: `scripts/nchu_reversal_seed_comparison.py`
