"""Resumable paired baselines and coverage-aware M4 reports (no training)."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from nchu_env import GateEnv
from nchu_m4_data import atomic_json, environment_options, sha, verify

CONTROLLERS = ("replay", "fixed", "actuated")


def baseline_case(root, controller, scenario, seed, out, deadline):
    contract = verify(root)
    fingerprint = sha(__file__)
    out = Path(out)
    if (out / "result.json").exists():
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        if (result["contract_sha256"] != contract["contract_sha256"] or result["runner_sha256"] != fingerprint
                or result["controller_name"] != controller or result["traffic_seed"] != seed or result["scenario"] != scenario):
            raise ValueError("Cached baseline belongs to a different request or runner")
        return result
    if time.monotonic() >= deadline:
        return None
    counts, options = environment_options(root, scenario)
    if controller == "replay":
        options["signal_plan"] = options.pop("pedestrian_plan")
    env = GateEnv(counts, **options)
    try:
        env.reset(seed=seed)
        while time.monotonic() < deadline:
            group = env.signal.phase // 4
            if controller == "fixed":
                switch = env.signal.elapsed >= 20
            elif controller == "actuated":
                demand = [sum(env.research.snapshot[a]["queue"] for a in arms) for arms in env.signal.arms]
                for vehicle in env.conn.edge.getLastStepVehicleIDs("P_in"):
                    if env.conn.vehicle.getSpeed(vehicle) < 0.1:
                        destination = env.conn.vehicle.getRoute(vehicle)[-1]
                        demand[0 if destination == "E_out" else 1] += 1
                switch = demand[1-group] > demand[group]
            else:
                switch = False
            _, _, terminated, truncated, info = env.step(1-group if switch else group)
            if terminated or truncated:
                valid = all(info[k] == 0 for k in ("collisions", "vehicle_teleports", "pedestrian_teleports",
                                                    "unfinished_vehicles", "unfinished_pedestrians"))
                result = {**info, "scenario": scenario, "traffic_seed": seed, "controller_name": controller,
                          "valid": valid, "runner_sha256": fingerprint,
                          "contract_sha256": contract["contract_sha256"]}
                out.mkdir(parents=True, exist_ok=True)
                atomic_json(out / "result.json", result)
                return result
        return None
    finally:
        env.close()


def baselines(root, deadline, stage="test"):
    root = Path(root)
    conf = verify(root)["config"]
    if stage == "test" and not (root / "selection.json").exists():
        raise ValueError("Freeze validation selection before running final test baselines")
    names = conf["test_scenarios"] if stage == "test" else ["offpeak"]
    seeds = conf["test_traffic_seeds"] if stage == "test" else [101]
    for scenario in names:
        for seed in seeds:
            for controller in CONTROLLERS:
                result = baseline_case(root, controller, scenario, seed,
                    root / ("baselines" if stage == "test" else "pilot_baselines") / controller / scenario / str(seed), deadline)
                if result is None:
                    return {"status": "paused", "stage": stage}
                print(json.dumps({"controller": controller, "scenario": scenario, "seed": seed, "valid": result["valid"]}), flush=True)
    return {"status": "complete", "stage": stage}


def flatten(result):
    row = {key: result.get(key) for key in (
        "scenario", "traffic_seed", "model_seed", "valid", "route_sha256", "seconds",
        "pedestrian_plan_sha256", "episode_reward", "vehicle_arrivals", "pedestrian_arrivals",
        "unfinished_vehicles", "unfinished_pedestrians", "collisions", "vehicle_teleports",
        "pedestrian_teleports", "emergency_braking", "emergency_stops", "safety_intervention_s")}
    row["method"] = result.get("algorithm", result.get("controller_name"))
    for prefix, key in (("vehicle", "effective_vehicle_wait"), ("pedestrian", "roadside_pedestrian_wait")):
        for suffix in ("mean_s", "p95_s", "max_s"):
            row[f"{prefix}_wait_{suffix}"] = result[key][suffix]
    for arm, stats in result["effective_vehicle_wait_by_origin"].items():
        row[f"{arm}_wait_mean_s"] = stats["mean_s"]
    row["worst_origin_wait_mean_s"] = max(v["mean_s"] for v in result["effective_vehicle_wait_by_origin"].values())
    row["max_queue"] = max(result["max_queue_by_arm"].values())
    return row


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap(left, right, *, repetitions=2000):
    """Independent model-seed resampling, shared traffic resampling; no trip pseudoreplication."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1] or left.shape[1] < 2:
        raise ValueError("Need method x common traffic matrices with at least two traffic seeds")
    rng = np.random.default_rng(421)
    samples = []
    for _ in range(repetitions):
        traffic = rng.integers(0, left.shape[1], left.shape[1])
        a = rng.integers(0, left.shape[0], left.shape[0])
        b = rng.integers(0, right.shape[0], right.shape[0])
        samples.append(float(left[a][:, traffic].mean() - right[b][:, traffic].mean()))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {"difference": float(left.mean()-right.mean()), "ci95_low": float(lo), "ci95_high": float(hi)}


def report(root, out):
    root, out = Path(root), Path(out)
    contract = verify(root)
    conf = contract["config"]
    out.mkdir(parents=True, exist_ok=True)
    training, progress = [], []
    for category, seeds in (("pilots", [11]), ("models", conf["training_seeds"])):
        for algorithm in conf["algorithms"]:
            for seed in seeds:
                path = root / category / f"{algorithm}-{seed}/state.json"
                state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                progress.append({"category": category, "algorithm": algorithm, "seed": seed,
                                 "episodes": state.get("completed_episodes", 0), "status": state.get("status", "not_started")})
                for item in state.get("history", []):
                    training.append({"category": category, "algorithm": algorithm, "model_seed": seed,
                                     "episode": item["episode"], "scenario": item["scenario"],
                                     "wall_s": item["wall_s"], "episode_reward": item["episode_reward"],
                                     "vehicle_wait_mean_s": item["effective_vehicle_wait"]["mean_s"],
                                     "emergency_braking": item["emergency_braking"], "emergency_stops": item["emergency_stops"]})
    rows, pilot_rows = [], []
    for folder, target in (("test", rows), ("baselines", rows), ("pilot_validation", pilot_rows), ("pilot_baselines", pilot_rows)):
        for path in (root / folder).rglob("result.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["contract_sha256"] != contract["contract_sha256"]:
                raise ValueError(f"Foreign result: {path}")
            target.append(flatten(result))
    # Reject mismatched traffic, horizon or nominal pedestrian program before comparing.
    for collection in (rows, pilot_rows):
        signatures = {}
        for row in collection:
            key = row["scenario"], row["traffic_seed"]
            signature = row["route_sha256"], row["seconds"], row["pedestrian_plan_sha256"]
            if key in signatures and signature != signatures[key]:
                raise ValueError(f"Unpaired traffic or pedestrian schedule: {key}")
            signatures[key] = signature
    comparisons = []
    expected = (len(conf["algorithms"])*len(conf["training_seeds"])+len(CONTROLLERS))*len(conf["test_scenarios"])*len(conf["test_traffic_seeds"])
    # Only report final intervals when every preregistered cell exists and is valid.
    methods = conf["algorithms"] + list(CONTROLLERS)
    cells = {(r["method"], r["model_seed"], r["scenario"], r["traffic_seed"]): r for r in rows}
    expected_keys = {(method, seed, scenario, traffic) for method in methods
                     for seed in (conf["training_seeds"] if method in conf["algorithms"] else [None])
                     for scenario in conf["test_scenarios"] for traffic in conf["test_traffic_seeds"]}
    complete = set(cells) == expected_keys and len(rows) == len(cells) and all(r["valid"] for r in rows)
    if complete:
        metrics = ("vehicle_wait_mean_s", "vehicle_wait_p95_s", "pedestrian_wait_mean_s", "pedestrian_wait_p95_s",
                   "P_wait_mean_s", "worst_origin_wait_mean_s", "episode_reward")
        for scenario in conf["test_scenarios"]:
            for left, right in (("DQN", "PPO"), *((a, b) for a in conf["algorithms"] for b in CONTROLLERS)):
                for metric in metrics:
                    def matrix(method):
                        return [[cells[method, seed, scenario, traffic][metric] for traffic in conf["test_traffic_seeds"]]
                                for seed in (conf["training_seeds"] if method in conf["algorithms"] else [None])]
                    comparisons.append({"scenario": scenario, "left": left, "right": right, "metric": metric,
                                        **paired_bootstrap(matrix(left), matrix(right))})
    write_csv(out / "progress.csv", progress)
    write_csv(out / "training.csv", training)
    write_csv(out / "pilot.csv", pilot_rows)
    write_csv(out / "test.csv", rows)
    # Always replace, so a formerly complete report cannot retain stale intervals.
    atomic_json(out / "comparisons.json", comparisons)
    if comparisons:
        write_csv(out / "comparisons.csv", comparisons)
    elif (out / "comparisons.csv").exists():
        (out / "comparisons.csv").unlink()
    summary = {"updated_utc": datetime.now(timezone.utc).isoformat(), "contract_sha256": contract["contract_sha256"],
               "basis": "synthetic", "formal_test_complete_and_valid": complete,
               "final_test_cases": len(rows), "expected_final_test_cases": expected,
               "pilot_cases": len(pilot_rows), "invalid_final_cases": sum(not r["valid"] for r in rows),
               "failed_training_episodes": [str(p.relative_to(root)) for p in root.rglob("failed_episode_*.json")],
               "training_progress": progress, "comparisons": len(comparisons),
               "note": "Pilot and training returns do not establish algorithm superiority. Emergency braking and safety interventions remain diagnostics even when valid=true. Bootstrap resamples model seeds independently and common traffic seeds jointly; only three model seeds limits precision."}
    atomic_json(out / "summary.json", summary)
    if training:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, category in zip(axes, ("pilots", "models")):
            for algorithm in conf["algorithms"]:
                for seed in ([11] if category == "pilots" else conf["training_seeds"]):
                    series = [r for r in training if r["category"] == category and r["algorithm"] == algorithm and r["model_seed"] == seed]
                    if series:
                        axis.plot([r["episode"] for r in series], [r["episode_reward"] for r in series], marker=".", label=f"{algorithm}-{seed}")
            axis.set(title=category, xlabel="Completed episode", ylabel="Balanced wait return")
            axis.grid(alpha=0.2)
            if axis.lines:
                axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "training.png", dpi=150)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("baselines", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stage", choices=("pilot", "test"), default="test")
    parser.add_argument("--budget-minutes", type=float, default=45)
    args = parser.parse_args()
    if args.command == "report":
        result = report(args.root, args.out or args.root / "report")
    else:
        result = baselines(args.root, time.monotonic()+max(0, args.budget_minutes*60), args.stage)
    print(json.dumps(result, indent=2))
