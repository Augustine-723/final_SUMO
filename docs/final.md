# NCHU main gate | Evaluation and submission

Authors: 林瑞裕、官奕愷. [English report](../submission/Report.pdf) · [Presentation](../submission/Presentation.pdf) · [Video](../submission/Demo.mp4) · [Code, checkpoints and raw results](../submission/Source_Code.zip).

The evaluation uses real site geometry and synthetic counts. Site-specific flow, signal timings and external calibration remain open. The Phase 6 [training run](https://github.com/Augustine-723/final_SUMO/actions/runs/45134925800) produced eight final checkpoints. The Phase 7 [evaluation run](https://github.com/Augustine-723/final_SUMO/actions/runs/45137746130) evaluated them with two baselines on 100 paired route files (SUMO 1.18). Each episode lasts 2,700 simulated seconds. The illustrative video was rendered locally with SUMO 1.24. Run versions and hashes accompany the models.

## Results

DQN reduced mean completed-vehicle wait relative to fixed timing in four profiles. The reduction ranged from 9.31% in balanced traffic to 26.65% off-peak. Under the gate reversal, the estimated DQN difference was less than 0.01 s. Queue-actuated control achieved the shortest mean vehicle wait among the core methods in every profile. PPO seed 22 had 152 incomplete trips in east-heavy demand. The pedestrian-reward pilot used training seed 11; the paired interval for pedestrian stopped time spans zero in the pedestrian peak. See [paired differences](../experiments/phase7/paired.csv), [means and standard deviations](../experiments/phase7/summary.csv) and [action diagnostics](../experiments/phase7/behavior.csv).

## Host and reproduction

In Antigravity, open the host checkout, inspect its origin and working tree, then fast-forward main. Preserve any uncommitted work and divergent history. From a clean main tracking this repository:

```bash
git remote get-url origin
git status --short --branch
git pull --ff-only origin main
(cd submission && sha256sum -c SHA256SUMS)
```

With no checkout, use `git clone https://github.com/Augustine-723/final_SUMO.git`. The three files named in the course proposal and the supplemental video are in `submission/`. Extract Source_Code.zip into a separate directory for the models and raw results. No retraining is required to inspect the outputs.

For a full rerun from the extracted archive with Python 3.11 and SUMO 1.18 (sumo/netconvert on PATH), install the CPU Torch build and requirements as in the Phase 7 workflow. Install reportlab and Pillow for document generation, FFmpeg and DejaVu / Noto Sans CJK fonts for rendering. From the extracted project root:

```bash
for profile in offpeak balanced directional reversal ped_peak; do
  for shard in 0 1 2 3; do
    python scripts/nchu_test_policies.py results/phase6 "$profile" "$shard" replay/shards
  done
done
python scripts/nchu_test_report.py replay/shards replay/analysis
python scripts/nchu_demo_video.py results/phase6 replay/video
python scripts/nchu_submission.py replay/analysis results/phase6 replay/video replay/submission
```

The report and slides describe the frozen experiment identified above. The CSV tables are rendered from results, while the discussion records the interpretation of that experiment. For a new experiment, update the interpretation and study identifiers before generating a new report.

## Reversal recovery follow-up

`scripts/nchu_reversal_recovery.py` replays the frozen DQN models trained with seeds 11, 22 and 33, plus queue-actuated control, on the Phase 7 `reversal` profile. The 80 episodes use traffic seeds 701–720, the original Phase 7 route files (all 20 route hashes match), and SUMO 1.18. No model is retrained. The northbound approach is `N_in`, the first approach in the configured N/E/S/W order.

The trace records each approach queue and the actual signal phase every five seconds. Recovery is checked against the environment's per-second queue samples: it is the elapsed time after the t=900 demand switch when the northbound queue first completes 60 consecutive seconds at two vehicles or fewer. A run without a qualifying window by t=1800 is reported as `not recovered`.

| Policy | Mean episode peak north queue | Mean episode peak south queue | Mean episode peak total queue | Mean north recovery | Unfinished trips |
|---|---:|---:|---:|---:|---:|
| DQN seed 11 | 9.90 | 5.20 | 12.40 | 126.2 s | 0 |
| DQN seed 22 | 6.20 | 5.05 | 8.10 | 72.6 s | 0 |
| DQN seed 33 | 6.20 | 5.05 | 8.10 | 72.6 s | 0 |
| Queue-actuated | 6.35 | 4.95 | 7.65 | 69.5 s | 0 |

Across these matched runs, DQN seed 11 averaged 3.7 more peak northbound vehicles, 4.3 more peak vehicles across all approaches, and 53.6 seconds longer northbound recovery than either DQN seed 22 or 33. Relative to actuated control, seed 11 averaged 3.55 more peak northbound vehicles, 4.75 more peak vehicles overall, and 56.7 seconds longer recovery. Every method recovered in all 20 episodes and all 80 episodes finished without unfinished vehicle trips. These are averages of per-episode maxima and recovery times, not maxima over the aggregate trace.

The replay used Python 3.11.16, Stable-Baselines3 2.4.1 and PyTorch 2.14.0+cpu with SUMO 1.18.0. The frozen model metadata records PyTorch 2.5.1+cpu for training; the weights were loaded for deterministic inference and not retrained.

The committed outputs are [`trace.csv`](../experiments/phase7/reversal_recovery/trace.csv), [`episodes.csv`](../experiments/phase7/reversal_recovery/episodes.csv), [`summary.csv`](../experiments/phase7/reversal_recovery/summary.csv), [`comparison.csv`](../experiments/phase7/reversal_recovery/comparison.csv) and the [north/south queue plot](../experiments/phase7/reversal_recovery/queues_around_switch.png). To reproduce after extracting the frozen model files from `submission/Source_Code.zip`, run `python scripts/nchu_reversal_recovery.py`.
