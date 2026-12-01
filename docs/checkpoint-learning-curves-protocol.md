# Checkpoint learning-curve experiment protocol

This protocol is frozen before training or evaluation. Its machine-readable definition is [configs/checkpoint_learning_curves.json](../configs/checkpoint_learning_curves.json), committed separately before implementation or score generation.

## Training

Reuse Phase 6's `GateEnv`, three synthetic traffic profiles, 19-value observations, two green-phase requests, queue reward, and DQN/PPO core network and optimizer settings. Train new models from scratch for seeds 11, 22, and 33. At each training seed, DQN and PPO consume the same shuffled profile sequence and per-episode traffic seeds. Each model trains for 150 complete 2,700-second episodes, or 81,000 five-second decisions.

Preserve DQN's Phase 6 exploration schedule in absolute interactions: its 0.55 fraction of the original 30-episode budget decays over 8,910 steps. For the extended budget this is an exploration fraction of 0.11, with the same final epsilon. Save episode 0 before learning and checkpoints at episodes 15, 30, 60, 90, 120, and 150. A checkpoint at a training boundary is saved only after the optimizer update for that boundary. Reloaded checkpoint timestep counters and hashes are recorded and verified.

## Validation and final comparison

Validate every checkpoint deterministically on the same six Phase 6 cases: off-peak, morning, and evening profiles, each with traffic seeds 101 and 102. Run Fixed-Time and queue-actuated once per case. Require identical generated route hashes across every checkpoint and controller for each profile/seed pair.

The prespecified episode-150 checkpoint for every algorithm/training-seed pair is evaluated on all five Phase 7 profiles using traffic seeds 801–820 per profile. These seeds are disjoint from the Phase 7 training/test seeds. Include Fixed-Time and queue-actuated once per profile/seed case and require route-hash identity across all controllers.

## Metrics and reporting

The primary metric is mean vehicle wait in seconds over **completed vehicle trips**. Learning-curve values average the six paired Phase 6 cases; report individual training seeds and their unweighted mean. Paired changes compare the same validation cases at episodes 0 and 150, and 30 and 150. Report scenario-level results, cumulative queue (vehicle-seconds), and unfinished vehicle and pedestrian trips. Raw per-episode queue reward is plotted separately as a training diagnostic, not as the primary performance claim.

No checkpoint selection, scenario, traffic seed, threshold, or analysis rule is changed after new scores are inspected.
