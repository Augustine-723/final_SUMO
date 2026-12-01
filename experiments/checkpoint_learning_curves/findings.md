# Checkpoint learning-curve experiment findings

## Protocol and measurement

The evaluation protocol was frozen before training in `configs/checkpoint_learning_curves.json`. Six models were trained from scratch for 150 episodes each (81,000 decisions per model). Phase 6 checkpoint validation uses six paired cases; the final Phase 7 matrix uses seeds 801-820 for each of five profiles. All pairing hashes are recorded in `evaluation_route_hashes.csv`.

The main outcome is mean vehicle wait in seconds over **completed vehicle trips only**. Cumulative queue is vehicle-seconds. Unfinished vehicles and pedestrians are reported separately. Raw queue reward is shown only as a training diagnostic. Runtime: Python 3.11.16, Stable-Baselines3 2.4.1, PyTorch 2.14.0+cpu, Gymnasium 0.29.1, TraCI 1.18.0, Eclipse SUMO sumo Version 1.18.0. The archived Phase 6 training used PyTorch 2.5.1; all six new models used the same recorded runtime.

## Paired validation changes

| Algorithm | Training seed | Episode 0 -> 150 wait change (s) | Episode 30 -> 150 wait change (s) |
|---|---:|---:|---:|
| DQN | 11 | -27.472 | 0.000 |
| DQN | 22 | -4.527 | 0.209 |
| DQN | 33 | -27.472 | 0.000 |
| DQN | three-seed mean | -19.824 | 0.070 |
| PPO | 11 | -3.132 | 0.000 |
| PPO | 22 | -2.237 | -3.538 |
| PPO | 33 | -4.771 | 0.000 |
| PPO | three-seed mean | -3.380 | -1.179 |

Negative changes indicate lower wait at the later checkpoint. `paired_checkpoint_changes.csv` also includes per-scenario changes, cumulative queue, and unfinished trips.

## Phase 7 final comparison by scenario

| Scenario | Controller/model | Training seed | Mean wait (s) | Mean cumulative queue (veh-s) | Unfinished vehicles | Unfinished pedestrians |
|---|---|---:|---:|---:|---:|---:|
| offpeak | Fixed-Time |  | 10.088 | 1603.3 | 0 | 0 |
| offpeak | queue-actuated |  | 7.118 | 1167.5 | 0 | 0 |
| offpeak | DQN | 11 | 7.340 | 1206.2 | 0 | 0 |
| offpeak | DQN | 22 | 7.324 | 1203.6 | 0 | 0 |
| offpeak | DQN | 33 | 7.340 | 1206.2 | 0 | 0 |
| offpeak | PPO | 11 | 7.340 | 1206.2 | 0 | 0 |
| offpeak | PPO | 22 | 7.340 | 1206.2 | 0 | 0 |
| offpeak | PPO | 33 | 7.340 | 1206.2 | 0 | 0 |
| balanced | Fixed-Time |  | 12.689 | 5161.1 | 0 | 0 |
| balanced | queue-actuated |  | 9.752 | 4023.8 | 0 | 0 |
| balanced | DQN | 11 | 10.338 | 4263.8 | 0 | 0 |
| balanced | DQN | 22 | 10.372 | 4276.4 | 0 | 0 |
| balanced | DQN | 33 | 10.346 | 4265.9 | 0 | 0 |
| balanced | PPO | 11 | 10.346 | 4265.9 | 0 | 0 |
| balanced | PPO | 22 | 10.346 | 4265.9 | 0 | 0 |
| balanced | PPO | 33 | 10.346 | 4265.9 | 0 | 0 |
| directional | Fixed-Time |  | 14.546 | 4597.9 | 0 | 0 |
| directional | queue-actuated |  | 8.744 | 2858.7 | 0 | 0 |
| directional | DQN | 11 | 32.836 | 10220.6 | 0 | 0 |
| directional | DQN | 22 | 12.890 | 4119.2 | 0 | 0 |
| directional | DQN | 33 | 12.939 | 4134.9 | 0 | 0 |
| directional | PPO | 11 | 12.939 | 4134.9 | 0 | 0 |
| directional | PPO | 22 | 12.939 | 4134.9 | 0 | 0 |
| directional | PPO | 33 | 12.939 | 4134.9 | 0 | 0 |
| reversal | Fixed-Time |  | 11.378 | 3117.8 | 0 | 0 |
| reversal | queue-actuated |  | 7.769 | 2188.0 | 0 | 0 |
| reversal | DQN | 11 | 9.053 | 2536.9 | 0 | 0 |
| reversal | DQN | 22 | 8.861 | 2487.2 | 0 | 0 |
| reversal | DQN | 33 | 9.053 | 2536.9 | 0 | 0 |
| reversal | PPO | 11 | 9.053 | 2536.9 | 0 | 0 |
| reversal | PPO | 22 | 9.053 | 2536.9 | 0 | 0 |
| reversal | PPO | 33 | 9.053 | 2536.9 | 0 | 0 |
| ped_peak | Fixed-Time |  | 16.995 | 6621.3 | 0 | 0 |
| ped_peak | queue-actuated |  | 10.592 | 4211.8 | 0 | 0 |
| ped_peak | DQN | 11 | 12.296 | 4898.4 | 0 | 0 |
| ped_peak | DQN | 22 | 11.942 | 4759.6 | 0 | 0 |
| ped_peak | DQN | 33 | 11.921 | 4748.4 | 0 | 0 |
| ped_peak | PPO | 11 | 11.921 | 4748.4 | 0 | 0 |
| ped_peak | PPO | 22 | 11.921 | 4748.4 | 0 | 0 |
| ped_peak | PPO | 33 | 11.921 | 4748.4 | 0 | 0 |

## Seed consistency and queue-actuated comparison

- **DQN:** Phase 6 mean wait improved from episode 0 to 150 for 3/3 training seeds and from episode 30 to 150 for 0/3. On the final Phase 7 matrix, mean wait was lower than queue-actuated in 0/15 training-seed/scenario comparisons across all five profiles. Mean wait was +2.862 s and cumulative queue was +901.0 vehicle-seconds relative to queue-actuated across those comparisons.
- **PPO:** Phase 6 mean wait improved from episode 0 to 150 for 3/3 training seeds and from episode 30 to 150 for 1/3. On the final Phase 7 matrix, mean wait was lower than queue-actuated in 0/15 training-seed/scenario comparisons across all five profiles. Mean wait was +1.525 s and cumulative queue was +488.5 vehicle-seconds relative to queue-actuated across those comparisons.

`phase7_vs_queue_actuated.csv` reports per-training-seed scenario differences in wait, cumulative queue, and unfinished trips against queue-actuated control. Traffic seeds are paired test cases, not independent training replicates.

## Files

- `checkpoint_validation_learning_curves.png`: validation mean vehicle wait
- `raw_training_reward.png`: raw per-episode reward diagnostic
- `checkpoint_validation_by_scenario.csv`: checkpoint/scenario metrics
- `paired_checkpoint_changes.csv`: matched checkpoint changes
- `phase7_scenario_summary.csv`: per-scenario final results
- `phase7_vs_queue_actuated.csv`: per-seed model/control comparisons
- `per_episode_training.csv`: training reward plus episode-level records
- `evaluation_route_hashes.csv`: route pairing verification
