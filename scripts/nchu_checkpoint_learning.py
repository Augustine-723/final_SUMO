#!/usr/bin/env python3
"""Train, evaluate, and report the frozen checkpoint learning-curve protocol."""

import argparse
import csv
import hashlib
import io
import json
import multiprocessing
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import (
    ProcessPoolExecutor, ThreadPoolExecutor, as_completed,
)
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from nchu_baselines import run as run_baseline
from nchu_demand import ROOT
from nchu_env import GateEnv
from nchu_test_policies import profile_file


PROTOCOL_PATH = ROOT / "configs/checkpoint_learning_curves.json"
PHASE6_PATH = ROOT / "configs/phase6.json"
PHASE7_PATH = ROOT / "configs/phase7.json"
DATA = ROOT / "data/nchu"
ALGORITHMS = {"DQN": DQN, "PPO": PPO}
BASELINE_NAMES = {"fixed": "Fixed-Time", "actuated": "queue-actuated"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


class CsvAppend:
    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(f"Evaluation output already exists: {self.path}")
        self.stream = self.path.open("w", newline="")
        self.writer = csv.DictWriter(
            self.stream, fieldnames=fieldnames, lineterminator="\n"
        )
        self.writer.writeheader()
        self.stream.flush()

    def append(self, row):
        self.writer.writerow(row)
        self.stream.flush()

    def close(self):
        self.stream.close()


def load_protocol():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    phase6_hash = sha256(PHASE6_PATH)
    phase7_hash = sha256(PHASE7_PATH)
    expected_hashes = protocol["source_config_sha256"]
    if (
        expected_hashes["phase6.json"] != phase6_hash
        or expected_hashes["phase7.json"] != phase7_hash
    ):
        raise ValueError("Phase 6/7 source config changed after protocol freeze")
    phase6 = json.loads(PHASE6_PATH.read_text())
    phase7 = json.loads(PHASE7_PATH.read_text())
    if protocol["training"]["training_seeds"] != phase6["training_seeds"]:
        raise ValueError("Training seeds differ from the frozen Phase 6 protocol")
    if protocol["checkpoint_validation"]["phase6_config_scenarios"] != phase6["scenarios"]:
        raise ValueError("Validation profiles differ from the frozen Phase 6 protocol")
    if protocol["checkpoint_validation"]["traffic_seeds"] != phase6["validation_traffic_seeds"]:
        raise ValueError("Validation seeds differ from the frozen Phase 6 protocol")
    if list(phase7["profiles"]) != protocol["final_phase7_comparison"]["phase7_config_profiles"]:
        raise ValueError("Phase 7 profiles differ from the frozen protocol")
    if (
        protocol["final_phase7_comparison"]["traffic_seeds"][0]
        <= phase7["traffic_seed_first"] + phase7["traffic_seed_count"] - 1
    ):
        raise ValueError("Phase 7 final traffic seeds overlap the frozen test matrix")
    final_seeds = protocol["final_phase7_comparison"]["traffic_seeds"]
    if (
        len(final_seeds) != 20
        or final_seeds != list(range(final_seeds[0], final_seeds[0] + 20))
    ):
        raise ValueError("Final Phase 7 matrix must use 20 consecutive fresh traffic seeds")
    episodes = protocol["training"]["episodes"]
    decisions = protocol["training"]["decisions_per_episode"]
    if (
        protocol["training"]["episode_seconds"] != 2700
        or protocol["training"]["decision_seconds"] != 5
        or decisions != 2700 // 5
        or protocol["training"]["decisions_per_model"] != episodes * decisions
    ):
        raise ValueError("Frozen episode and decision budgets are inconsistent")
    expected_checkpoints = [0, 15, 30, 60, 90, 120, 150]
    if protocol["training"]["checkpoint_episodes"] != expected_checkpoints:
        raise ValueError("Unexpected checkpoint boundaries in frozen protocol")
    return protocol, phase6, phase7


def training_schedule(config, seed, episodes):
    """Reproduce the original Phase 6 shuffled profile/traffic-seed schedule."""
    order = random.Random(seed)
    profiles = config["scenarios"].copy()
    sequence = []
    while len(sequence) <= episodes:
        order.shuffle(profiles)
        for name in profiles:
            sequence.append(
                (name, 1_000_000 + seed * 10000 + len(sequence))
            )
    return sequence


def run_directory(root, algorithm, seed):
    return root / "runs" / f"policy-{algorithm}-core-{seed}"


class TrainingTraffic(gym.Env):
    """Phase 6 traffic-profile schedule around the existing GateEnv."""

    metadata = {"render_modes": []}

    def __init__(self, sequence):
        super().__init__()
        self.sequence = sequence
        self.index = 0
        self.env = GateEnv(DATA / sequence[0][0])
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        self.horizon = self.env.horizon
        self.history = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.index >= len(self.sequence):
            raise RuntimeError("Training schedule was exhausted before learning ended")
        self.env.close()
        counts_name, traffic_seed = self.sequence[self.index]
        self.index += 1
        self.env = GateEnv(DATA / counts_name)
        if self.env.horizon != self.horizon:
            raise ValueError("Phase 6 profiles must have equal episode durations")
        observation, info = self.env.reset(seed=traffic_seed)
        self.episode_return = 0.0
        self.episode_route_hash = info["route_sha256"]
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += reward
        if terminated or truncated:
            counts_name, traffic_seed = self.sequence[self.index - 1]
            if info["route_sha256"] != self.episode_route_hash:
                raise RuntimeError("Training route hash changed within an episode")
            self.history.append({
                "episode": self.index,
                "counts": counts_name,
                "traffic_seed": traffic_seed,
                "training_return": self.episode_return,
                **info,
            })
        return observation, reward, terminated, truncated, info

    def close(self):
        self.env.close()


class BoundaryDQN(DQN):
    """Save DQN checkpoints only after the boundary's optimizer update."""

    def set_checkpoint_boundaries(self, checkpoints):
        self._checkpoint_paths = checkpoints
        self._saved_checkpoint_steps = []
        self._checkpoint_updates = {}

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "_checkpoint_paths", "_saved_checkpoint_steps", "_checkpoint_updates"
        ]

    def train(self, gradient_steps, batch_size):
        result = super().train(gradient_steps, batch_size)
        path = self._checkpoint_paths.get(self.num_timesteps)
        if path is not None:
            self.save(path)
            self._saved_checkpoint_steps.append(self.num_timesteps)
            self._checkpoint_updates[self.num_timesteps] = self._n_updates
        return result


def training_config(algorithm, phase6, protocol, episodes):
    config = phase6[algorithm].copy()
    if algorithm == "DQN":
        absolute_decay_steps = round(
            phase6["DQN"]["exploration_fraction"]
            * phase6["episodes"]
            * protocol["training"]["decisions_per_episode"]
        )
        total_steps = episodes * protocol["training"]["decisions_per_episode"]
        config["exploration_fraction"] = min(
            1.0, absolute_decay_steps / total_steps
        )
    return config


def create_model(algorithm, seed, env, config):
    torch.set_num_threads(1)
    model_class = BoundaryDQN if algorithm == "DQN" else PPO
    return model_class(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        policy_kwargs={"net_arch": [64, 64]},
        **config,
    )


def train_one(algorithm, seed, output_root, episodes=None, checkpoint_episodes=None):
    protocol, phase6, _ = load_protocol()
    full_run = episodes is None
    episode_count = protocol["training"]["episodes"] if full_run else episodes
    decisions = protocol["training"]["decisions_per_episode"]
    checkpoints = (
        protocol["training"]["checkpoint_episodes"]
        if full_run
        else checkpoint_episodes or [0, episode_count]
    )
    if checkpoints[0] != 0 or checkpoints[-1] != episode_count:
        raise ValueError("Checkpoint schedule must include episode 0 and final episode")
    if any((boundary * decisions) % 4 for boundary in checkpoints[1:]):
        raise ValueError("DQN checkpoint boundaries must align with train_freq=4")
    dest = run_directory(output_root, algorithm, seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing model run: {dest}")

    sequence = training_schedule(phase6, seed, episode_count)
    env = TrainingTraffic(sequence)
    stage_context = tempfile.TemporaryDirectory(
        prefix=f".{dest.name}-", dir=dest.parent
    )
    stage = Path(stage_context.name)
    checkpoint_paths = {
        boundary * decisions: stage / f"checkpoint-episode-{boundary:03d}.zip"
        for boundary in checkpoints
    }
    config = training_config(algorithm, phase6, protocol, episode_count)
    model = None
    try:
        model = create_model(algorithm, seed, env, config)
        model.save(checkpoint_paths[0])

        if algorithm == "DQN":
            model.set_checkpoint_boundaries(
                {
                    step: path for step, path in checkpoint_paths.items()
                    if step != 0
                }
            )
            total_steps = episode_count * decisions
            model.learn(total_timesteps=total_steps, log_interval=1)
            expected_steps = [
                boundary * decisions for boundary in checkpoints[1:]
            ]
            if model._saved_checkpoint_steps != expected_steps:
                raise RuntimeError(
                    "DQN checkpoints were not saved after each boundary update"
                )
            optimizer_updates = model._checkpoint_updates
        else:
            optimizer_updates = {0: model._n_updates}
            trained_through = 0
            for boundary in checkpoints[1:]:
                target_step = boundary * decisions
                chunk_steps = target_step - trained_through * decisions
                updates_before = model._n_updates
                model.learn(
                    total_timesteps=chunk_steps,
                    reset_num_timesteps=(trained_through == 0),
                    log_interval=1,
                    progress_bar=False,
                )
                if model.num_timesteps != target_step or model._n_updates <= updates_before:
                    raise RuntimeError(
                        f"PPO did not finish its optimizer update at episode {boundary}"
                    )
                model.save(checkpoint_paths[target_step])
                optimizer_updates[target_step] = model._n_updates
                trained_through = boundary

        total_steps = episode_count * decisions
        if (
            model.num_timesteps != total_steps
            or len(env.history) != episode_count
            or env.index != episode_count + 1
            or model._n_updates < 1
        ):
            raise RuntimeError("Incomplete training or missing optimizer updates")
        if any(not torch.isfinite(parameter).all().item()
               for parameter in model.policy.parameters()):
            raise RuntimeError("Nonfinite policy parameters")

        training_rows = env.history
        write_csv(stage / "training.csv", training_rows)

        checkpoint_rows = []
        checkpoint_hashes = {}
        for boundary in checkpoints:
            step = boundary * decisions
            checkpoint_path = checkpoint_paths[step]
            if not checkpoint_path.is_file():
                raise RuntimeError(f"Missing checkpoint at episode {boundary}")
            loaded = ALGORITHMS[algorithm].load(checkpoint_path, device="cpu")
            if loaded.num_timesteps != step:
                raise RuntimeError(
                    f"Checkpoint timestep mismatch at episode {boundary}: "
                    f"{loaded.num_timesteps} != {step}"
                )
            if boundary == episode_count:
                for key, tensor in model.policy.state_dict().items():
                    if not torch.equal(tensor, loaded.policy.state_dict()[key]):
                        raise RuntimeError(f"Final reloaded policy differs at {key}")
            file_hash = sha256(checkpoint_path)
            checkpoint_hashes[str(boundary)] = file_hash
            checkpoint_rows.append({
                "episode": boundary,
                "timesteps": step,
                "optimizer_updates": optimizer_updates.get(step, ""),
                "sha256": file_hash,
                "bytes": checkpoint_path.stat().st_size,
                "reload_timesteps_verified": loaded.num_timesteps,
                "save_timing": (
                    "before_learning" if boundary == 0 else "after_optimizer_update"
                ),
                "saved_after_optimizer_update": boundary > 0 and (
                    algorithm == "PPO" or step in model._checkpoint_updates
                ),
            })
            del loaded
        write_csv(stage / "checkpoints.csv", checkpoint_rows)

        input_hashes = {
            name: sha256(DATA / name) for name in phase6["scenarios"]
        }
        metadata = {
            "algorithm": algorithm,
            "variant": "core",
            "training_seed": seed,
            "episodes": episode_count,
            "decisions_per_episode": decisions,
            "decisions": total_steps,
            "checkpoint_episodes": checkpoints,
            "checkpoint_sha256": checkpoint_hashes,
            "training_config": config,
            "policy_layers": [64, 64],
            "optimizer_updates_final": model._n_updates,
            "training_schedule": [
                {"counts": name, "traffic_seed": traffic_seed,
                 "route_sha256": row["route_sha256"]}
                for (name, traffic_seed), row in zip(sequence, training_rows)
            ],
            "input_sha256": input_hashes,
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "source_config_sha256": {
                "phase6.json": sha256(PHASE6_PATH),
                "phase7.json": sha256(PHASE7_PATH),
            },
            "python": platform.python_version(),
            "versions": {
                package: version(package)
                for package in (
                    "stable-baselines3", "torch", "gymnasium", "traci",
                    "numpy", "matplotlib",
                )
            },
            "sumo": subprocess.check_output(
                ["sumo", "--version"], text=True
            ).splitlines()[0],
        }
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        os.rename(stage, dest)
        print(
            f"Completed {algorithm} seed {seed}: {episode_count} episodes, "
            f"{total_steps} decisions, checkpoints {checkpoints}",
            flush=True,
        )
    finally:
        env.close()
        stage_context.cleanup()


def run_train_jobs(output_root, workers):
    protocol, _, _ = load_protocol()
    jobs = [
        (algorithm, seed)
        for algorithm in protocol["training"]["algorithms"]
        for seed in protocol["training"]["training_seeds"]
    ]
    command_base = [
        sys.executable, str(Path(__file__).resolve()), "train-one"
    ]
    output_root.mkdir(parents=True, exist_ok=True)

    def invoke(algorithm, seed):
        command = command_base + [
            "--algorithm", algorithm, "--seed", str(seed),
            "--out", str(output_root),
        ]
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        return algorithm, seed, completed

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(invoke, algorithm, seed) for algorithm, seed in jobs]
        for future in as_completed(futures):
            algorithm, seed, completed = future.result()
            if completed.returncode:
                failures.append((algorithm, seed, completed.stderr, completed.stdout))
                print(f"FAILED {algorithm} seed {seed}", flush=True)
            else:
                print(completed.stdout.strip(), flush=True)
    if failures:
        messages = "\n".join(
            f"{algorithm} seed {seed}\n{stdout}\n{stderr}"
            for algorithm, seed, stderr, stdout in failures
        )
        raise RuntimeError(f"Training jobs failed:\n{messages}")
    verify_training_pairing(output_root, protocol)


def verify_training_pairing(output_root, protocol):
    pair_rows = []
    for seed in protocol["training"]["training_seeds"]:
        dqn = read_csv(run_directory(output_root, "DQN", seed) / "training.csv")
        ppo = read_csv(run_directory(output_root, "PPO", seed) / "training.csv")
        if len(dqn) != 150 or len(ppo) != 150:
            raise ValueError(f"Expected 150 episodes per model for seed {seed}")
        for dqn_row, ppo_row in zip(dqn, ppo):
            same = all(
                dqn_row[key] == ppo_row[key]
                for key in ("episode", "counts", "traffic_seed", "route_sha256")
            )
            if not same:
                raise ValueError(
                    f"DQN/PPO training routes differ for training seed {seed}, "
                    f"episode {dqn_row['episode']}"
                )
            pair_rows.append({
                "training_seed": seed,
                "episode": dqn_row["episode"],
                "counts": dqn_row["counts"],
                "traffic_seed": dqn_row["traffic_seed"],
                "route_sha256": dqn_row["route_sha256"],
                "algorithms_match": True,
            })
    write_csv(output_root / "training_route_pairing.csv", pair_rows)


def evaluate_model(model, counts, traffic_seed):
    env = GateEnv(counts)
    try:
        observation, reset_info = env.reset(seed=traffic_seed)
        while True:
            action = int(model.predict(observation, deterministic=True)[0])
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                if info["route_sha256"] != reset_info["route_sha256"]:
                    raise RuntimeError("Evaluation route hash changed within a run")
                return info
    finally:
        env.close()


def evaluation_row(dataset, scenario, traffic_seed, info, controller,
                   algorithm="", training_seed="", checkpoint_episode=""):
    return {
        "dataset": dataset,
        "scenario": scenario,
        "traffic_seed": traffic_seed,
        "controller": controller,
        "algorithm": algorithm,
        "training_seed": training_seed,
        "checkpoint_episode": checkpoint_episode,
        "route_sha256": info["route_sha256"],
        "seconds": info["seconds"],
        "vehicle_arrivals": info["vehicle_arrivals"],
        "unfinished_vehicles": info["unfinished_vehicles"],
        "unfinished_pedestrians": info["unfinished_pedestrians"],
        "mean_vehicle_wait_s": info["mean_vehicle_wait_s"],
        "mean_vehicle_trip_s": info["mean_vehicle_trip_s"],
        "mean_total_queue": info["mean_total_queue"],
        "cumulative_queue_vehicle_s": -info["episode_reward"],
        "collisions": info["collisions"],
        "vehicle_teleports": info["vehicle_teleports"],
    }


def evaluate_checkpoint_batch(job):
    algorithm, seed, episode, checkpoint_path, validation_cases, final_cases = job
    torch.set_num_threads(1)
    model = ALGORITHMS[algorithm].load(checkpoint_path, device="cpu")
    expected_steps = episode * 540
    if model.num_timesteps != expected_steps:
        raise ValueError(f"Checkpoint timestep mismatch: {checkpoint_path}")
    rows = []
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        for scenario, traffic_seed, counts in validation_cases:
            info = evaluate_model(model, counts, traffic_seed)
            rows.append(evaluation_row(
                "phase6_validation", scenario, traffic_seed, info,
                algorithm, algorithm, seed, episode,
            ))
        if final_cases:
            for scenario, traffic_seed, counts in final_cases:
                info = evaluate_model(model, counts, traffic_seed)
                rows.append(evaluation_row(
                    "phase7_final", scenario, traffic_seed, info,
                    algorithm, algorithm, seed, episode,
                ))
    return rows


def evaluate_baseline_case(job):
    dataset, scenario, traffic_seed, counts = job
    rows = []
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        for baseline_key, controller in BASELINE_NAMES.items():
            info = run_baseline(counts, traffic_seed, baseline_key)
            rows.append(evaluation_row(
                dataset, scenario, traffic_seed, info, controller
            ))
    return rows


def evaluate_all(output_root, workers=4):
    if workers < 1:
        raise ValueError("Evaluation worker count must be positive")
    protocol, phase6, phase7 = load_protocol()
    model_jobs = []
    for algorithm in protocol["training"]["algorithms"]:
        for seed in protocol["training"]["training_seeds"]:
            folder = run_directory(output_root, algorithm, seed)
            metadata = json.loads((folder / "run.json").read_text())
            for episode, expected_hash in metadata["checkpoint_sha256"].items():
                checkpoint = folder / f"checkpoint-episode-{int(episode):03d}.zip"
                if sha256(checkpoint) != expected_hash:
                    raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
                model_jobs.append((algorithm, seed, int(episode), checkpoint))

    phase6_path = output_root / "checkpoint_validation.csv"
    phase7_path = output_root / "phase7_final_evaluations.csv"
    validation_columns = list(evaluation_row(
        "", "", 0, {
            "route_sha256": "", "seconds": 0, "vehicle_arrivals": 0,
            "unfinished_vehicles": 0, "unfinished_pedestrians": 0,
            "mean_vehicle_wait_s": 0, "mean_vehicle_trip_s": 0,
            "mean_total_queue": 0, "episode_reward": 0, "collisions": 0,
            "vehicle_teleports": 0,
        }, ""
    ))
    canonical_routes = {}
    route_observations = {}
    validation_cases = [
        (scenario, traffic_seed, DATA / scenario)
        for scenario in phase6["scenarios"]
        for traffic_seed in protocol["checkpoint_validation"]["traffic_seeds"]
    ]
    phase7_inputs = output_root / "phase7_inputs"
    final_cases = []
    for scenario in protocol["final_phase7_comparison"]["phase7_config_profiles"]:
        counts = profile_file(scenario, phase7_inputs)
        final_cases.extend(
            (scenario, traffic_seed, counts)
            for traffic_seed in protocol["final_phase7_comparison"]["traffic_seeds"]
        )

    evaluation_jobs = [
        ("model", algorithm, seed, episode, checkpoint, validation_cases,
         final_cases if episode == protocol["training"]["episodes"] else [])
        for algorithm, seed, episode, checkpoint in model_jobs
    ]
    evaluation_jobs.extend(
        ("baseline", dataset, scenario, traffic_seed, counts)
        for dataset, cases in (
            ("phase6_validation", validation_cases),
            ("phase7_final", final_cases),
        )
        for scenario, traffic_seed, counts in cases
    )

    def record_route(dataset, scenario, traffic_seed, info):
        key = (dataset, scenario, traffic_seed)
        route_hash = info["route_sha256"]
        previous = canonical_routes.setdefault(key, route_hash)
        if route_hash != previous:
            raise ValueError(f"Route mismatch for paired evaluation {key}")
        route_observations[key] = route_observations.get(key, 0) + 1

    validation_writer = CsvAppend(phase6_path, validation_columns)
    final_writer = CsvAppend(phase7_path, validation_columns)
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            futures = []
            for job in evaluation_jobs:
                if job[0] == "model":
                    _, algorithm, seed, episode, checkpoint, val_cases, test_cases = job
                    future = pool.submit(
                        evaluate_checkpoint_batch,
                        (algorithm, seed, episode, checkpoint, val_cases, test_cases),
                    )
                else:
                    _, dataset, scenario, traffic_seed, counts = job
                    future = pool.submit(
                        evaluate_baseline_case,
                        (dataset, scenario, traffic_seed, counts),
                    )
                futures.append(future)

            for index, future in enumerate(as_completed(futures), start=1):
                for row in future.result():
                    dataset = row["dataset"]
                    scenario = row["scenario"]
                    traffic_seed = int(row["traffic_seed"])
                    record_route(dataset, scenario, traffic_seed, row)
                    writer = (
                        validation_writer
                        if dataset == "phase6_validation"
                        else final_writer
                    )
                    writer.append(row)
                if index % 20 == 0 or index == len(futures):
                    print(
                        f"Completed {index}/{len(futures)} evaluation batches",
                        flush=True,
                    )
    finally:
        validation_writer.close()
        final_writer.close()

    route_rows = [
        {
            "dataset": dataset,
            "scenario": scenario,
            "traffic_seed": traffic_seed,
            "route_sha256": route_hash,
            "paired_evaluations": route_observations[(dataset, scenario, traffic_seed)],
        }
        for (dataset, scenario, traffic_seed), route_hash in sorted(canonical_routes.items())
    ]
    expected_phase6_count = 2 + len(model_jobs)
    expected_phase7_count = 2 + len(protocol["training"]["algorithms"]) * len(
        protocol["training"]["training_seeds"]
    )
    for row in route_rows:
        expected = (
            expected_phase6_count
            if row["dataset"] == "phase6_validation"
            else expected_phase7_count
        )
        if row["paired_evaluations"] != expected:
            raise ValueError(
                f"Incomplete route pairing {row['dataset']} {row['scenario']} "
                f"{row['traffic_seed']}: {row['paired_evaluations']} != {expected}"
            )
    write_csv(output_root / "evaluation_route_hashes.csv", route_rows)
    if len(route_rows) != 6 + 5 * 20:
        raise ValueError(f"Unexpected number of evaluation route hashes: {len(route_rows)}")
    print(
        f"Route hashes verified: {len(route_rows)} evaluation cases; "
        f"{expected_phase6_count} paired Phase 6 evaluations and "
        f"{expected_phase7_count} paired Phase 7 evaluations per case",
        flush=True,
    )


def mean_value(rows, field):
    values = [float(row[field]) for row in rows if row[field] not in ("", "None", None)]
    return sum(values) / len(values) if values else None


def summarize_validation(output_root, protocol):
    rows = read_csv(output_root / "checkpoint_validation.csv")
    model_rows = [row for row in rows if row["algorithm"]]
    checkpoints = protocol["training"]["checkpoint_episodes"]
    by_seed_scenario = {}
    scenario_rows = []
    for algorithm in protocol["training"]["algorithms"]:
        for seed in protocol["training"]["training_seeds"]:
            for episode in checkpoints:
                selected = [
                    row for row in model_rows
                    if row["algorithm"] == algorithm
                    and int(row["training_seed"]) == seed
                    and int(row["checkpoint_episode"]) == episode
                ]
                cases = {
                    (row["scenario"], row["traffic_seed"]) for row in selected
                }
                if len(selected) != 6 or len(cases) != 6:
                    raise ValueError(
                        f"Incomplete Phase 6 validation for {algorithm} seed {seed} "
                        f"episode {episode}"
                    )
                by_seed_scenario[algorithm, seed, episode, "all"] = selected
                for scenario in protocol["checkpoint_validation"]["phase6_config_scenarios"]:
                    scenario_cases = [
                        row for row in selected if row["scenario"] == scenario
                    ]
                    summary = {
                        "algorithm": algorithm,
                        "training_seed": seed,
                        "checkpoint_episode": episode,
                        "scenario": scenario,
                        "cases": len(scenario_cases),
                        "mean_vehicle_wait_s": mean_value(
                            scenario_cases, "mean_vehicle_wait_s"
                        ),
                        "mean_total_queue": mean_value(
                            scenario_cases, "mean_total_queue"
                        ),
                        "mean_cumulative_queue_vehicle_s": mean_value(
                            scenario_cases, "cumulative_queue_vehicle_s"
                        ),
                        "unfinished_vehicles": sum(
                            int(row["unfinished_vehicles"]) for row in scenario_cases
                        ),
                        "unfinished_pedestrians": sum(
                            int(row["unfinished_pedestrians"]) for row in scenario_cases
                        ),
                    }
                    scenario_rows.append(summary)
                    by_seed_scenario[algorithm, seed, episode, scenario] = scenario_cases
    write_csv(output_root / "checkpoint_validation_by_scenario.csv", scenario_rows)

    curve_rows = []
    aggregate_rows = []
    for algorithm in protocol["training"]["algorithms"]:
        for episode in checkpoints:
            per_seed = []
            for seed in protocol["training"]["training_seeds"]:
                selected = by_seed_scenario[algorithm, seed, episode, "all"]
                wait = mean_value(selected, "mean_vehicle_wait_s")
                queue = mean_value(selected, "cumulative_queue_vehicle_s")
                curve_rows.append({
                    "algorithm": algorithm,
                    "training_seed": seed,
                    "checkpoint_episode": episode,
                    "mean_vehicle_wait_s": wait,
                    "mean_cumulative_queue_vehicle_s": queue,
                    "unfinished_vehicles": sum(
                        int(row["unfinished_vehicles"]) for row in selected
                    ),
                    "unfinished_pedestrians": sum(
                        int(row["unfinished_pedestrians"]) for row in selected
                    ),
                })
                per_seed.append((wait, queue))
            aggregate_rows.append({
                "algorithm": algorithm,
                "checkpoint_episode": episode,
                "training_seeds": len(per_seed),
                "mean_vehicle_wait_s": sum(item[0] for item in per_seed) / len(per_seed),
                "mean_cumulative_queue_vehicle_s": (
                    sum(item[1] for item in per_seed) / len(per_seed)
                ),
            })
    write_csv(output_root / "learning_curve_by_seed.csv", curve_rows)
    write_csv(output_root / "learning_curve_mean.csv", aggregate_rows)

    paired_rows = []
    for algorithm in protocol["training"]["algorithms"]:
        for start, end in ((0, 150), (30, 150)):
            for seed in protocol["training"]["training_seeds"]:
                early = by_seed_scenario[algorithm, seed, start, "all"]
                late = by_seed_scenario[algorithm, seed, end, "all"]
                early_map = {
                    (row["scenario"], row["traffic_seed"]): row for row in early
                }
                late_map = {
                    (row["scenario"], row["traffic_seed"]): row for row in late
                }
                if set(early_map) != set(late_map):
                    raise ValueError("Paired validation cases differ across checkpoints")
                for scenario in ["all"] + protocol["checkpoint_validation"]["phase6_config_scenarios"]:
                    keys = list(early_map) if scenario == "all" else [
                        key for key in early_map if key[0] == scenario
                    ]
                    first = [early_map[key] for key in keys]
                    last = [late_map[key] for key in keys]
                    paired_rows.append({
                        "algorithm": algorithm,
                        "training_seed": seed,
                        "contrast": f"episode_{start}_to_{end}",
                        "scenario": scenario,
                        "paired_cases": len(keys),
                        "mean_vehicle_wait_change_s": (
                            mean_value(last, "mean_vehicle_wait_s")
                            - mean_value(first, "mean_vehicle_wait_s")
                        ),
                        "mean_cumulative_queue_change_vehicle_s": (
                            mean_value(last, "cumulative_queue_vehicle_s")
                            - mean_value(first, "cumulative_queue_vehicle_s")
                        ),
                        "unfinished_vehicles_change": (
                            sum(int(row["unfinished_vehicles"]) for row in last)
                            - sum(int(row["unfinished_vehicles"]) for row in first)
                        ),
                        "unfinished_pedestrians_change": (
                            sum(int(row["unfinished_pedestrians"]) for row in last)
                            - sum(int(row["unfinished_pedestrians"]) for row in first)
                        ),
                    })
            for scenario in ["all"] + protocol["checkpoint_validation"]["phase6_config_scenarios"]:
                seed_rows = [
                    row for row in paired_rows
                    if row["algorithm"] == algorithm
                    and row["contrast"] == f"episode_{start}_to_{end}"
                    and row["scenario"] == scenario
                ]
                paired_rows.append({
                    "algorithm": algorithm,
                    "training_seed": "three_seed_mean",
                    "contrast": f"episode_{start}_to_{end}",
                    "scenario": scenario,
                    "paired_cases": 3,
                    "mean_vehicle_wait_change_s": mean_value(
                        seed_rows, "mean_vehicle_wait_change_s"
                    ),
                    "mean_cumulative_queue_change_vehicle_s": mean_value(
                        seed_rows, "mean_cumulative_queue_change_vehicle_s"
                    ),
                    "unfinished_vehicles_change": mean_value(
                        seed_rows, "unfinished_vehicles_change"
                    ),
                    "unfinished_pedestrians_change": mean_value(
                        seed_rows, "unfinished_pedestrians_change"
                    ),
                })
    write_csv(output_root / "paired_checkpoint_changes.csv", paired_rows)
    return curve_rows, aggregate_rows


def summarize_final_phase7(output_root, protocol):
    rows = read_csv(output_root / "phase7_final_evaluations.csv")
    output_rows = []
    profiles = protocol["final_phase7_comparison"]["phase7_config_profiles"]
    for profile in profiles:
        for controller in ["Fixed-Time", "queue-actuated"]:
            selected = [
                row for row in rows
                if row["scenario"] == profile and row["controller"] == controller
            ]
            if len(selected) != 20 or len({row["traffic_seed"] for row in selected}) != 20:
                raise ValueError(f"Incomplete Phase 7 baseline results: {profile} {controller}")
            output_rows.append(aggregate_final_rows(
                selected, profile, controller, "", ""
            ))
        for algorithm in protocol["training"]["algorithms"]:
            for seed in protocol["training"]["training_seeds"]:
                selected = [
                    row for row in rows
                    if row["scenario"] == profile
                    and row["algorithm"] == algorithm
                    and int(row["training_seed"]) == seed
                ]
                if len(selected) != 20 or len({row["traffic_seed"] for row in selected}) != 20:
                    raise ValueError(
                        f"Incomplete Phase 7 model results: {profile} {algorithm} seed {seed}"
                    )
                output_rows.append(aggregate_final_rows(
                    selected, profile, algorithm, algorithm, seed
                ))
    write_csv(output_root / "phase7_scenario_summary.csv", output_rows)
    wait_by_key = {
        (row["scenario"], row["controller"]): float(row["mean_vehicle_wait_s"])
        for row in output_rows
    }
    queue_by_key = {
        (row["scenario"], row["controller"]): float(
            row["mean_cumulative_queue_vehicle_s"]
        )
        for row in output_rows
    }
    vehicles_by_key = {
        (row["scenario"], row["controller"]): int(row["unfinished_vehicles"])
        for row in output_rows
    }
    pedestrians_by_key = {
        (row["scenario"], row["controller"]): int(row["unfinished_pedestrians"])
        for row in output_rows
    }
    comparisons = []
    for row in output_rows:
        if not row["algorithm"]:
            continue
        base_wait = wait_by_key[row["scenario"], "queue-actuated"]
        comparisons.append({
            "scenario": row["scenario"],
            "algorithm": row["algorithm"],
            "training_seed": row["training_seed"],
            "mean_vehicle_wait_s": row["mean_vehicle_wait_s"],
            "queue_actuated_mean_vehicle_wait_s": base_wait,
            "wait_change_vs_queue_actuated_s": (
                float(row["mean_vehicle_wait_s"]) - base_wait
            ),
            "mean_cumulative_queue_vehicle_s": row["mean_cumulative_queue_vehicle_s"],
            "queue_change_vs_queue_actuated_vehicle_s": (
                float(row["mean_cumulative_queue_vehicle_s"])
                - queue_by_key[row["scenario"], "queue-actuated"]
            ),
            "unfinished_vehicles": row["unfinished_vehicles"],
            "unfinished_vehicles_change_vs_queue_actuated": (
                int(row["unfinished_vehicles"])
                - vehicles_by_key[row["scenario"], "queue-actuated"]
            ),
            "unfinished_pedestrians": row["unfinished_pedestrians"],
            "unfinished_pedestrians_change_vs_queue_actuated": (
                int(row["unfinished_pedestrians"])
                - pedestrians_by_key[row["scenario"], "queue-actuated"]
            ),
        })
    write_csv(output_root / "phase7_vs_queue_actuated.csv", comparisons)
    return output_rows, comparisons


def aggregate_final_rows(rows, scenario, controller, algorithm, seed):
    return {
        "scenario": scenario,
        "controller": controller,
        "algorithm": algorithm,
        "training_seed": seed,
        "cases": len(rows),
        "mean_vehicle_wait_s": mean_value(rows, "mean_vehicle_wait_s"),
        "mean_total_queue": mean_value(rows, "mean_total_queue"),
        "mean_cumulative_queue_vehicle_s": mean_value(
            rows, "cumulative_queue_vehicle_s"
        ),
        "unfinished_vehicles": sum(int(row["unfinished_vehicles"]) for row in rows),
        "unfinished_pedestrians": sum(
            int(row["unfinished_pedestrians"]) for row in rows
        ),
        "collisions": sum(int(row["collisions"]) for row in rows),
        "vehicle_teleports": sum(int(row["vehicle_teleports"]) for row in rows),
    }


def plot_results(output_root, protocol, curve_rows):
    colors = {"DQN": "tab:blue", "PPO": "tab:orange"}
    episodes = protocol["training"]["checkpoint_episodes"]
    fig, axis = plt.subplots(figsize=(8, 5))
    for algorithm in protocol["training"]["algorithms"]:
        runs = {
            seed: [
                next(row["mean_vehicle_wait_s"] for row in curve_rows
                     if row["algorithm"] == algorithm
                     and int(row["training_seed"]) == seed
                     and int(row["checkpoint_episode"]) == episode)
                for episode in episodes
            ]
            for seed in protocol["training"]["training_seeds"]
        }
        for seed, values in runs.items():
            axis.plot(
                episodes, values, color=colors[algorithm], alpha=0.32,
                linewidth=1.1, marker="o", markersize=3,
                label=f"{algorithm} seed {seed}",
            )
        mean_values = [
            sum(values[index] for values in runs.values()) / len(runs)
            for index in range(len(episodes))
        ]
        axis.plot(
            episodes, mean_values, color=colors[algorithm], linewidth=3,
            marker="o", markersize=5, label=f"{algorithm} three-seed mean",
        )
    axis.set(
        xlabel="Training episode",
        ylabel="Mean vehicle wait (s; completed trips)",
        title="Phase 6 checkpoint validation on six paired cases",
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_root / "checkpoint_validation_learning_curves.png", dpi=180)
    plt.close(fig)

    training_rows = []
    for algorithm in protocol["training"]["algorithms"]:
        for seed in protocol["training"]["training_seeds"]:
            folder = run_directory(output_root, algorithm, seed)
            for row in read_csv(folder / "training.csv"):
                training_rows.append({
                    "algorithm": algorithm,
                    "training_seed": seed,
                    "episode": int(row["episode"]),
                    "counts": row["counts"],
                    "traffic_seed": row["traffic_seed"],
                    "route_sha256": row["route_sha256"],
                    "episode_reward": float(row["episode_reward"]),
                    "training_return": float(row["training_return"]),
                    "mean_vehicle_wait_s": row["mean_vehicle_wait_s"],
                    "mean_total_queue": row["mean_total_queue"],
                    "cumulative_queue_vehicle_s": -float(row["episode_reward"]),
                    "unfinished_vehicles": row["unfinished_vehicles"],
                    "unfinished_pedestrians": row["unfinished_pedestrians"],
                })
    reward_fig, reward_axis = plt.subplots(figsize=(9, 5))
    for algorithm in protocol["training"]["algorithms"]:
        algorithm_rows = [
            row for row in training_rows if row["algorithm"] == algorithm
        ]
        for seed in protocol["training"]["training_seeds"]:
            values = [
                next(float(row["episode_reward"]) for row in algorithm_rows
                     if int(row["training_seed"]) == seed
                     and int(row["episode"]) == episode)
                for episode in range(1, 151)
            ]
            reward_axis.plot(
                range(1, 151), values, color=colors[algorithm], alpha=0.28,
                linewidth=0.8,
            )
        mean_rewards = [
            sum(
                float(row["episode_reward"])
                for row in algorithm_rows if int(row["episode"]) == episode
            ) / 3
            for episode in range(1, 151)
        ]
        reward_axis.plot(
            range(1, 151), mean_rewards, color=colors[algorithm],
            linewidth=2.5, label=f"{algorithm} three-seed mean",
        )
    reward_axis.set(
        xlabel="Training episode",
        ylabel="Raw episode queue reward (vehicle-seconds; higher is better)",
        title="Training reward diagnostic (not the validation metric)",
    )
    reward_axis.grid(alpha=0.25)
    reward_axis.legend()
    reward_fig.tight_layout()
    reward_fig.savefig(output_root / "raw_training_reward.png", dpi=180)
    plt.close(reward_fig)
    write_csv(output_root / "per_episode_training.csv", training_rows)


def write_findings(output_root, protocol, curve_rows, aggregate_rows,
                   final_rows, final_comparisons):
    runtime = json.loads(
        (run_directory(output_root, "DQN", 11) / "run.json").read_text()
    )
    versions = runtime["versions"]
    runtime_summary = (
        f"Runtime: Python {runtime['python']}, Stable-Baselines3 "
        f"{versions['stable-baselines3']}, PyTorch {versions['torch']}, "
        f"Gymnasium {versions['gymnasium']}, TraCI {versions['traci']}, "
        f"{runtime['sumo']}."
    )

    def curve(algorithm, seed, episode):
        return next(
            float(row["mean_vehicle_wait_s"]) for row in curve_rows
            if row["algorithm"] == algorithm
            and row["training_seed"] == seed
            and int(row["checkpoint_episode"]) == episode
        )

    lines = [
        "# Checkpoint learning-curve experiment findings",
        "",
        "## Protocol and measurement",
        "",
        "The evaluation protocol was frozen before training in "
        "`configs/checkpoint_learning_curves.json`. Six models were trained from "
        "scratch for 150 episodes each (81,000 decisions per model). Phase 6 "
        "checkpoint validation uses six paired cases; the final Phase 7 matrix "
        "uses seeds 801-820 for each of five profiles. All pairing hashes are "
        "recorded in `evaluation_route_hashes.csv`.",
        "",
        "The main outcome is mean vehicle wait in seconds over **completed "
        "vehicle trips only**. Cumulative queue is vehicle-seconds. Unfinished "
        "vehicles and pedestrians are reported separately. Raw queue reward is "
        f"shown only as a training diagnostic. {runtime_summary} The archived "
        "Phase 6 training used PyTorch 2.5.1; all six new models used the same "
        "recorded runtime.",
        "",
        "## Paired validation changes",
        "",
        "| Algorithm | Training seed | Episode 0 -> 150 wait change (s) | Episode 30 -> 150 wait change (s) |",
        "|---|---:|---:|---:|",
    ]
    for algorithm in protocol["training"]["algorithms"]:
        for seed in protocol["training"]["training_seeds"]:
            lines.append(
                f"| {algorithm} | {seed} | "
                f"{curve(algorithm, seed, 150) - curve(algorithm, seed, 0):.3f} | "
                f"{curve(algorithm, seed, 150) - curve(algorithm, seed, 30):.3f} |"
            )
        lines.append(
            f"| {algorithm} | three-seed mean | "
            f"{sum(curve(algorithm, seed, 150) - curve(algorithm, seed, 0) for seed in protocol['training']['training_seeds']) / 3:.3f} | "
            f"{sum(curve(algorithm, seed, 150) - curve(algorithm, seed, 30) for seed in protocol['training']['training_seeds']) / 3:.3f} |"
        )

    lines.extend([
        "",
        "Negative changes indicate lower wait at the later checkpoint. "
        "`paired_checkpoint_changes.csv` also includes per-scenario changes, "
        "cumulative queue, and unfinished trips.",
        "",
        "## Phase 7 final comparison by scenario",
        "",
        "| Scenario | Controller/model | Training seed | Mean wait (s) | Mean cumulative queue (veh-s) | Unfinished vehicles | Unfinished pedestrians |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in final_rows:
        label = row["controller"] if not row["algorithm"] else row["algorithm"]
        lines.append(
            f"| {row['scenario']} | {label} | {row['training_seed']} | "
            f"{float(row['mean_vehicle_wait_s']):.3f} | "
            f"{float(row['mean_cumulative_queue_vehicle_s']):.1f} | "
            f"{row['unfinished_vehicles']} | {row['unfinished_pedestrians']} |"
        )
    lines.extend([
        "",
        "## Seed consistency and queue-actuated comparison",
        "",
    ])
    for algorithm in protocol["training"]["algorithms"]:
        episode_150 = [
            row for row in curve_rows
            if row["algorithm"] == algorithm and int(row["checkpoint_episode"]) == 150
        ]
        improved_0_150 = sum(
            curve(algorithm, int(late["training_seed"]), 150)
            < curve(algorithm, int(late["training_seed"]), 0)
            for late in episode_150
        )
        improved_30_150 = sum(
            curve(algorithm, int(late["training_seed"]), 150)
            < curve(algorithm, int(late["training_seed"]), 30)
            for late in episode_150
        )
        selected_comparisons = [
            row for row in final_comparisons if row["algorithm"] == algorithm
        ]
        lines.append(
            f"- **{algorithm}:** Phase 6 mean wait improved from episode 0 to 150 "
            f"for {improved_0_150}/3 training seeds and from episode 30 to 150 "
            f"for {improved_30_150}/3. On the final Phase 7 matrix, mean wait "
            f"was lower than queue-actuated in "
            f"{sum(float(row['wait_change_vs_queue_actuated_s']) < 0 for row in selected_comparisons)}"
            f"/{len(selected_comparisons)} training-seed/scenario comparisons "
            f"across all five profiles. Mean wait was "
            f"{mean_value(selected_comparisons, 'wait_change_vs_queue_actuated_s'):+.3f} s "
            f"and cumulative queue was "
            f"{mean_value(selected_comparisons, 'queue_change_vs_queue_actuated_vehicle_s'):+.1f} "
            f"vehicle-seconds relative to queue-actuated across those comparisons."
        )
    lines.extend([
        "",
        "`phase7_vs_queue_actuated.csv` reports per-training-seed scenario "
        "differences in wait, cumulative queue, and unfinished trips against "
        "queue-actuated control. Traffic seeds are paired test cases, not "
        "independent training replicates.",
        "",
        "## Files",
        "",
        "- `checkpoint_validation_learning_curves.png`: validation mean vehicle wait",
        "- `raw_training_reward.png`: raw per-episode reward diagnostic",
        "- `checkpoint_validation_by_scenario.csv`: checkpoint/scenario metrics",
        "- `paired_checkpoint_changes.csv`: matched checkpoint changes",
        "- `phase7_scenario_summary.csv`: per-scenario final results",
        "- `phase7_vs_queue_actuated.csv`: per-seed model/control comparisons",
        "- `per_episode_training.csv`: training reward plus episode-level records",
        "- `evaluation_route_hashes.csv`: route pairing verification",
    ])
    (output_root / "findings.md").write_text("\n".join(lines) + "\n")


def summarize(output_root):
    protocol, _, _ = load_protocol()
    verify_training_pairing(output_root, protocol)
    curve_rows, aggregate_rows = summarize_validation(output_root, protocol)
    final_rows, final_comparisons = summarize_final_phase7(output_root, protocol)
    plot_results(output_root, protocol, curve_rows)
    write_findings(
        output_root, protocol, curve_rows, aggregate_rows,
        final_rows, final_comparisons,
    )
    checkpoint_manifest = []
    run_metadata = []
    for algorithm in protocol["training"]["algorithms"]:
        for seed in protocol["training"]["training_seeds"]:
            folder = run_directory(output_root, algorithm, seed)
            metadata = json.loads((folder / "run.json").read_text())
            run_metadata.append(metadata)
            checkpoint_rows = read_csv(folder / "checkpoints.csv")
            for row in checkpoint_rows:
                if int(row["episode"]) == 0:
                    row["save_timing"] = "before_learning"
                    row["saved_after_optimizer_update"] = "False"
                else:
                    row["save_timing"] = "after_optimizer_update"
                    row["saved_after_optimizer_update"] = "True"
                checkpoint_manifest.append({
                    "algorithm": algorithm,
                    "training_seed": seed,
                    **row,
                })
            write_csv(folder / "checkpoints.csv", checkpoint_rows)
    write_csv(output_root / "checkpoint_manifest.csv", checkpoint_manifest)
    (output_root / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n"
    )
    create_checkpoint_archive(output_root, protocol)
    export_compact_results(output_root)
    print("Summary, paired changes, and figures generated.", flush=True)


def create_checkpoint_archive(output_root, protocol):
    archive_path = output_root / "checkpoint_artifacts.zip"
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        archive.write(PROTOCOL_PATH, "configs/checkpoint_learning_curves.json")
        for algorithm in protocol["training"]["algorithms"]:
            for seed in protocol["training"]["training_seeds"]:
                folder = run_directory(output_root, algorithm, seed)
                run_name = f"policy-{algorithm}-core-{seed}"
                for episode in protocol["training"]["checkpoint_episodes"]:
                    checkpoint = folder / f"checkpoint-episode-{episode:03d}.zip"
                    archive.write(checkpoint, f"{run_name}/{checkpoint.name}")
                for name in ("run.json", "checkpoints.csv"):
                    archive.write(folder / name, f"{run_name}/{name}")
        archive.write(
            output_root / "checkpoint_manifest.csv",
            "checkpoint_manifest.csv",
        )


def export_compact_results(output_root):
    destination = ROOT / "experiments/checkpoint_learning_curves"
    destination.mkdir(parents=True, exist_ok=True)
    files = (
        "checkpoint_validation.csv",
        "phase7_final_evaluations.csv",
        "evaluation_route_hashes.csv",
        "training_route_pairing.csv",
        "per_episode_training.csv",
        "checkpoint_manifest.csv",
        "run_metadata.json",
        "checkpoint_validation_by_scenario.csv",
        "learning_curve_by_seed.csv",
        "learning_curve_mean.csv",
        "paired_checkpoint_changes.csv",
        "phase7_scenario_summary.csv",
        "phase7_vs_queue_actuated.csv",
        "checkpoint_validation_learning_curves.png",
        "raw_training_reward.png",
        "findings.md",
    )
    for name in files:
        shutil.copy2(output_root / name, destination / name)


def smoke_test():
    protocol, phase6, _ = load_protocol()
    validation_scenario = phase6["scenarios"][0]
    traffic_seed = protocol["checkpoint_validation"]["traffic_seeds"][0]
    with tempfile.TemporaryDirectory(prefix="nchu-learning-smoke-") as temp:
        output_root = Path(temp)
        for algorithm in protocol["training"]["algorithms"]:
            train_one(
                algorithm, 11, output_root, episodes=3, checkpoint_episodes=[0, 3]
            )
            folder = run_directory(output_root, algorithm, 11)
            final_checkpoint = folder / "checkpoint-episode-003.zip"
            model = ALGORITHMS[algorithm].load(final_checkpoint, device="cpu")
            if model.num_timesteps != 3 * protocol["training"]["decisions_per_episode"]:
                raise RuntimeError(f"{algorithm} smoke checkpoint timestep mismatch")
            result = evaluate_model(
                model, DATA / validation_scenario, traffic_seed
            )
            if result["seconds"] != 2700 or not result["route_sha256"]:
                raise RuntimeError(f"{algorithm} smoke evaluation did not finish")
            print(
                f"{algorithm} smoke train/save/reload/evaluate passed "
                f"({model.num_timesteps} decisions)",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke_parser = subparsers.add_parser("smoke")
    train_parser = subparsers.add_parser("train-one")
    train_parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    train_parser.add_argument("--seed", type=int, choices=[11, 22, 33], required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    all_parser = subparsers.add_parser("train-all")
    all_parser.add_argument("--out", type=Path, required=True)
    all_parser.add_argument("--workers", type=int, default=3)
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--out", type=Path, required=True)
    eval_parser.add_argument("--workers", type=int, default=4)
    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--out", type=Path, required=True)
    all_run_parser = subparsers.add_parser("all")
    all_run_parser.add_argument("--out", type=Path, required=True)
    all_run_parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    if args.command == "smoke":
        smoke_test()
    elif args.command == "train-one":
        train_one(args.algorithm, args.seed, args.out)
    elif args.command == "train-all":
        run_train_jobs(args.out, args.workers)
    elif args.command == "evaluate":
        evaluate_all(args.out, args.workers)
    elif args.command == "summarize":
        summarize(args.out)
    elif args.command == "all":
        smoke_test()
        run_train_jobs(args.out, args.workers)
        evaluate_all(args.out, args.workers)
        summarize(args.out)


if __name__ == "__main__":
    main()
