"""Replay frozen DQN seeds and actuated control on paired reversal traffic."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from nchu_demand import ARMS, ROOT
from nchu_env import GateEnv
from nchu_test_policies import profile_file
from nchu_train import DQN, save_csv

CONF = json.loads((ROOT / "configs/phase7.json").read_text())
SCENARIO = "reversal"
NORTH_INDEX = ARMS.index("N")
SOUTH_INDEX = ARMS.index("S")
SWITCH_TIME = 900
DEMAND_END = 1800
RECOVERY_SECONDS = 60
PHASE_NAMES = (
    "EW_green", "EW_clearance", "EW_yellow", "EW_all_red",
    "NS_green", "NS_clearance", "NS_yellow", "NS_all_red",
)


def load_dqn_models(root):
    models = {}
    for seed in CONF["models"]:
        directory = root / f"policy-DQN-core-{seed}"
        metadata_path = directory / "run.json"
        checkpoint = directory / "final.zip"
        metadata = json.loads(metadata_path.read_text())
        if metadata["algorithm"] != "DQN" or metadata["variant"] != "core":
            raise ValueError(f"Unexpected checkpoint metadata: {metadata_path}")
        if metadata["training_seed"] != seed:
            raise ValueError(f"Checkpoint seed mismatch: {metadata_path}")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metadata["model_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        models[seed] = DQN.load(checkpoint, device="cpu")
    if set(models) != {11, 22, 33}:
        raise ValueError("Expected the three frozen DQN models, seeds 11, 22, and 33")
    return models


def actuated_action(env):
    group = env.signal.phase // 4
    demand = [
        sum(env.queues[ARMS.index(arm)] for arm in arms)
        for arms in env.signal.arms
    ]
    return 1 - group if demand[1 - group] > demand[group] else group


def recovery_time(samples):
    consecutive = 0
    previous_time = None
    for sample in samples:
        time_s = sample["time_s"]
        if not SWITCH_TIME < time_s <= DEMAND_END:
            continue
        if previous_time is None or time_s != previous_time + 1:
            consecutive = 0
        if sample["queues"][NORTH_INDEX] <= 2:
            consecutive += 1
            if consecutive == RECOVERY_SECONDS:
                return time_s - SWITCH_TIME
        else:
            consecutive = 0
        previous_time = time_s
    return "not recovered"


def episode(policy, model_seed, model, counts, traffic_seed, trace_rows):
    env = GateEnv(counts, record_step_seconds=True)
    samples = []
    try:
        observation, reset_info = env.reset(seed=traffic_seed)
        while True:
            if policy == "actuated":
                action = actuated_action(env)
            else:
                action = int(model.predict(observation, deterministic=True)[0])
            observation, _, terminated, truncated, info = env.step(action)
            samples.extend(env.last_step_samples)
            for sample in env.last_step_samples:
                time_s = sample["time_s"]
                if time_s % 5:
                    continue
                phase_index = sample["phase_index"]
                north, east, south, west = sample["queues"]
                trace_rows.append({
                    "scenario": SCENARIO,
                    "policy": policy,
                    "model_seed": "" if model_seed is None else model_seed,
                    "traffic_seed": traffic_seed,
                    "time_s": time_s,
                    "demand_period": (
                        "pre_switch" if time_s < SWITCH_TIME
                        else "switch" if time_s == SWITCH_TIME
                        else "post_switch"
                    ),
                    "demand_switch": int(time_s == SWITCH_TIME),
                    "north_queue": north,
                    "east_queue": east,
                    "south_queue": south,
                    "west_queue": west,
                    "total_queue": north + east + south + west,
                    "signal_phase_index": phase_index,
                    "signal_phase": PHASE_NAMES[phase_index],
                    "signal_state": sample["phase_state"],
                })
            if terminated or truncated:
                if info["route_sha256"] != reset_info["route_sha256"]:
                    raise ValueError("Route hash changed during an episode")
                if info["seconds"] != env.horizon:
                    raise ValueError(f"Unexpected episode length: {info['seconds']}")
                if len(samples) != env.horizon:
                    raise ValueError(f"Missing per-second queue samples for seed {traffic_seed}")
                break

        peaks = {
            "peak_north_queue": max(sample["queues"][NORTH_INDEX] for sample in samples),
            "peak_east_queue": max(sample["queues"][1] for sample in samples),
            "peak_south_queue": max(sample["queues"][SOUTH_INDEX] for sample in samples),
            "peak_west_queue": max(sample["queues"][3] for sample in samples),
            "peak_total_queue": max(sum(sample["queues"]) for sample in samples),
        }
        return {
            "scenario": SCENARIO,
            "policy": policy,
            "model_seed": "" if model_seed is None else model_seed,
            "traffic_seed": traffic_seed,
            "route_sha256": info["route_sha256"],
            "seconds": info["seconds"],
            **peaks,
            "unfinished_vehicles": info["unfinished_vehicles"],
            "unfinished_pedestrians": info["unfinished_pedestrians"],
            "vehicle_arrivals": info["vehicle_arrivals"],
            "collisions": info["collisions"],
            "vehicle_teleports": info["vehicle_teleports"],
            "north_recovery_seconds": recovery_time(samples),
        }
    finally:
        env.close()


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(episodes):
    groups = defaultdict(list)
    for row in episodes:
        groups[row["policy"], str(row["model_seed"])].append(row)
    output = []
    for (policy, model_seed), rows in sorted(groups.items()):
        recoveries = [
            row["north_recovery_seconds"] for row in rows
            if row["north_recovery_seconds"] != "not recovered"
        ]
        output.append({
            "policy": policy,
            "model_seed": model_seed,
            "episodes": len(rows),
            "mean_peak_north_queue": round(
                sum(row["peak_north_queue"] for row in rows) / len(rows), 4
            ),
            "mean_peak_south_queue": round(
                sum(row["peak_south_queue"] for row in rows) / len(rows), 4
            ),
            "mean_peak_total_queue": round(
                sum(row["peak_total_queue"] for row in rows) / len(rows), 4
            ),
            "mean_unfinished_vehicles": round(
                sum(row["unfinished_vehicles"] for row in rows) / len(rows), 4
            ),
            "total_unfinished_vehicles": sum(row["unfinished_vehicles"] for row in rows),
            "episodes_with_unfinished_vehicles": sum(
                row["unfinished_vehicles"] > 0 for row in rows
            ),
            "recovered_episodes": len(recoveries),
            "not_recovered_episodes": len(rows) - len(recoveries),
            "mean_north_recovery_seconds": (
                round(sum(recoveries) / len(recoveries), 4) if recoveries else "not recovered"
            ),
        })
    return output


def comparisons(summary):
    by_key = {(row["policy"], row["model_seed"]): row for row in summary}
    reference = by_key["DQN", "11"]
    output = []
    for policy, model_seed in (("DQN", "22"), ("DQN", "33"), ("actuated", "")):
        current = by_key[policy, model_seed]
        recovery_diff = "not comparable"
        if (
            reference["mean_north_recovery_seconds"] != "not recovered"
            and current["mean_north_recovery_seconds"] != "not recovered"
        ):
            recovery_diff = round(
                current["mean_north_recovery_seconds"]
                - reference["mean_north_recovery_seconds"], 4
            )
        output.append({
            "comparison": f"DQN_seed11_minus_{policy}{('_seed' + model_seed) if model_seed else ''}",
            "reference_policy": "DQN",
            "reference_model_seed": "11",
            "comparison_policy": policy,
            "comparison_model_seed": model_seed,
            "dqn11_minus_comparison_mean_peak_north_queue_veh": round(
                reference["mean_peak_north_queue"] - current["mean_peak_north_queue"], 4
            ),
            "dqn11_minus_comparison_mean_peak_south_queue_veh": round(
                reference["mean_peak_south_queue"] - current["mean_peak_south_queue"], 4
            ),
            "dqn11_minus_comparison_mean_peak_total_queue_veh": round(
                reference["mean_peak_total_queue"] - current["mean_peak_total_queue"], 4
            ),
            "dqn11_minus_comparison_total_unfinished_vehicles": (
                reference["total_unfinished_vehicles"] - current["total_unfinished_vehicles"]
            ),
            "dqn11_minus_comparison_not_recovered_episodes": (
                reference["not_recovered_episodes"] - current["not_recovered_episodes"]
            ),
            "dqn11_minus_comparison_mean_north_recovery_seconds": (
                -recovery_diff if isinstance(recovery_diff, (float, int)) else recovery_diff
            ),
        })
    return output


def plot_queues(trace_rows, path):
    start, end = SWITCH_TIME - 300, SWITCH_TIME + 300
    policies = [("DQN", "11", "DQN seed 11"), ("DQN", "22", "DQN seed 22"),
                ("DQN", "33", "DQN seed 33"), ("actuated", "", "Actuated")]
    colors = ("#c16a36", "#315e98", "#238071", "#535e69")
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for axis, approach, title in zip(
        axes, ("north_queue", "south_queue"), ("Northbound queue", "Southbound queue")
    ):
        for (policy, seed, label), color in zip(policies, colors):
            values = defaultdict(list)
            for row in trace_rows:
                if row["policy"] != policy or str(row["model_seed"]) != seed:
                    continue
                if start <= row["time_s"] <= end and row["time_s"] % 5 == 0:
                    values[row["time_s"]].append(row[approach])
            times = sorted(values)
            means = [sum(values[time]) / len(values[time]) for time in times]
            axis.plot(times, means, label=label, color=color, linewidth=1.8)
        axis.axvline(SWITCH_TIME, color="#a94432", linestyle="--", linewidth=1.2)
        axis.set_ylabel("Mean queued vehicles")
        axis.set_title(title, loc="left")
        axis.grid(axis="y", color="#d9ded8", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Simulation time (s)")
    axes[-1].set_xticks(range(start, end + 1, 60))
    axes[0].legend(ncol=2, frameon=False, loc="upper right")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def verify_routes(episodes, seeds):
    expected = {(seed, policy, model_seed) for seed in seeds
                for policy, model_seed in [("actuated", ""), ("DQN", 11), ("DQN", 22), ("DQN", 33)]}
    actual = {(row["traffic_seed"], row["policy"],
               "" if row["model_seed"] == "" else int(row["model_seed"])) for row in episodes}
    if actual != expected or len(episodes) != len(expected):
        raise ValueError("The replay is missing or duplicating one or more episodes")
    for seed in seeds:
        hashes = {row["route_sha256"] for row in episodes if row["traffic_seed"] == seed}
        if len(hashes) != 1:
            raise ValueError(f"Route hashes do not match for traffic seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "results/phase6")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "experiments/phase7/reversal_recovery"
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if SCENARIO not in CONF["profiles"]:
        raise ValueError("The reversal scenario is missing from configs/phase7.json")
    if ARMS != "NESW" or len(CONF["profiles"][SCENARIO]["vehicles"]) != 2:
        raise ValueError("The reversal demand must contain two N/E/S/W 900-second intervals")
    seeds = args.seeds or list(range(
        CONF["traffic_seed_first"],
        CONF["traffic_seed_first"] + CONF["traffic_seed_count"],
    ))
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Traffic seeds must be unique non-negative integers")
    torch.set_num_threads(1)
    models = load_dqn_models(args.models)
    args.out.mkdir(parents=True, exist_ok=True)
    counts = profile_file(SCENARIO, args.out / "inputs")
    trace_rows = []
    episode_rows = []
    for traffic_seed in seeds:
        for policy, model_seed, model in [
            ("actuated", None, None),
            *(("DQN", seed, models[seed]) for seed in CONF["models"]),
        ]:
            print(f"Running {policy}{' seed ' + str(model_seed) if model_seed else ''} / traffic {traffic_seed}", flush=True)
            episode_rows.append(
                episode(policy, model_seed, model, counts, traffic_seed, trace_rows)
            )
    verify_routes(episode_rows, seeds)
    expected_trace_rows = len(episode_rows) * (
        900 * len(CONF["profiles"][SCENARIO]["vehicles"]) + 900
    ) // 5
    if len(trace_rows) != expected_trace_rows:
        raise ValueError(f"Expected {expected_trace_rows} trace rows, got {len(trace_rows)}")
    if any(row["time_s"] % 5 for row in trace_rows):
        raise ValueError("Trace output must sample every five simulated seconds")
    if sum(row["demand_switch"] for row in trace_rows) != len(episode_rows):
        raise ValueError("Every episode must have exactly one trace row at the t=900 switch")
    summary_rows = aggregate(episode_rows)
    comparison_rows = comparisons(summary_rows)
    sumo_version = subprocess.run(
        ["sumo", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    for row in episode_rows:
        row["sumo_version"] = sumo_version
    for row in summary_rows:
        row["sumo_version"] = sumo_version
    write_rows(args.out / "trace.csv", trace_rows)
    write_rows(args.out / "episodes.csv", episode_rows)
    write_rows(args.out / "summary.csv", summary_rows)
    write_rows(args.out / "comparison.csv", comparison_rows)
    plot_queues(trace_rows, args.out / "queues_around_switch.png")
    print(f"Trace rows: {len(trace_rows)}")
    print(f"Episode summaries: {len(episode_rows)}")
    print(f"Matched route hashes: {len(seeds)}")
    print(f"Output directory: {args.out}")
    for row in comparison_rows:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
