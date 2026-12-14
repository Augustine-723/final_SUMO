"""Run one auditable replay/fixed/actuated episode; never train a policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from nchu_demand import ROOT
from nchu_env import GateEnv
from nchu_research_metrics import COMPONENTS, PROFILES, reward_from_components
from nchu_scenario import verify_crossings


def run(counts, out, *, controller="replay", signal_plan=None, pedestrian_plan=None, pedestrian_directions=None,
        reward_profile="balanced_wait", seed=42):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory; previous experiment results are preserved")
    if controller == "replay" and signal_plan is None:
        raise ValueError("Replay requires a finite, validated signal plan")
    if controller != "replay" and signal_plan is not None:
        raise ValueError("A fixed/actuated experiment must not silently replay a supplied timeline")
    env = GateEnv(counts, reward_profile=reward_profile, observation_version="research_v1",
                  signal_plan=signal_plan, pedestrian_plan=pedestrian_plan,
                  pedestrian_directions=pedestrian_directions, record_trace=True)
    sources = ["nchu_env.py", "nchu_signal_plan.py", "nchu_research_metrics.py", "nchu_demand.py", "nchu_parking.py"]
    source_hashes = {name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() for name in sources}
    try:
        _, metadata = env.reset(seed=seed)
        total = 0.0
        component_totals = {key: 0.0 for key in COMPONENTS}
        while True:
            group = env.signal.phase // 4
            if controller == "fixed":
                switch = env.signal.elapsed >= 20
            elif controller == "actuated":
                demand = [sum(env.research.snapshot[a]["queue"] for a in arms) for arms in env.signal.arms]
                for vehicle in env.conn.edge.getLastStepVehicleIDs("P_in"):
                    if env.conn.vehicle.getSpeed(vehicle) < 0.1:
                        destination = env.conn.vehicle.getRoute(vehicle)[-1]
                        demand[0 if destination == "E_out" else 1] += 1
                switch = demand[1 - group] > demand[group]
            else:
                switch = False
            action = 1 - group if switch else group
            observation, reward, terminated, truncated, info = env.step(action)
            if not env.observation_space.contains(observation):
                raise RuntimeError("Observation outside versioned research space")
            if not math.isclose(reward, reward_from_components(reward_profile, info["step_reward_components"]), abs_tol=1e-7):
                raise RuntimeError("Per-step reward cannot be reconstructed from costs")
            total += reward
            for key in COMPONENTS:
                component_totals[key] += info["step_reward_components"][key]
            if terminated or truncated:
                break
        if not math.isclose(total, info["episode_reward"], abs_tol=1e-6):
            raise RuntimeError("Episode reward accounting mismatch")
        for key in COMPONENTS:
            if not math.isclose(component_totals[key], info["reward_components"][key], abs_tol=1e-6):
                raise RuntimeError(f"Cost accounting mismatch for {key}")
        out.mkdir(parents=True, exist_ok=True)
        for file in env.directory.iterdir():
            if file.is_file():
                shutil.copy2(file, out / file.name)
        errors = []
        if info["unfinished_vehicles"] or info["unfinished_pedestrians"]:
            errors.append("Unfinished users; completed-user averages cannot establish improvement")
        for key in ("collisions", "vehicle_teleports", "pedestrian_teleports"):
            if info[key]:
                errors.append(f"{key}={info[key]}")
        try:
            info["verified_crossings"] = verify_crossings(out)
        except ValueError as error:
            info["verified_crossings"] = None
            errors.append(str(error))
        info["experiment_controller"] = controller
        info["validation_errors"] = errors
        (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        metadata.update({"controller": controller, "sumo_step_s": 0.2, "decision_interval_s": 5,
                         "counts_sha256": hashlib.sha256(Path(counts).read_bytes()).hexdigest(),
                         "pedestrian_directions_sha256": hashlib.sha256(Path(pedestrian_directions).read_bytes()).hexdigest() if pedestrian_directions else None,
                         "signal_trace_sha256": hashlib.sha256((out / "signal_trace.csv").read_bytes()).hexdigest(),
                         "source_sha256": source_hashes,
                         "source_changed_during_run": any(source_hashes[name] != hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                                                           for name in sources),
                         "training_performed": False})
        (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return info
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, help="Directory produced by nchu_field.py")
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--signal-plan", type=Path)
    parser.add_argument("--pedestrian-directions", type=Path)
    parser.add_argument("--pedestrian-plan", type=Path, help="Shared independent pedestrian timetable for vehicle control")
    parser.add_argument("--controller", choices=("replay", "fixed", "actuated"), default="replay")
    parser.add_argument("--reward-profile", choices=PROFILES, default="balanced_wait")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prepared and any((args.counts, args.signal_plan, args.pedestrian_directions, args.pedestrian_plan)):
        parser.error("Use --prepared or explicit input files, not both")
    counts = args.prepared / "counts.csv" if args.prepared else args.counts
    plan = args.prepared / "signal_plan.json" if args.prepared and args.controller == "replay" else args.signal_plan
    pedestrian_plan = args.prepared / "signal_plan.json" if args.prepared and args.controller != "replay" else args.pedestrian_plan
    directions = args.prepared / "pedestrian_directions.json" if args.prepared else args.pedestrian_directions
    if counts is None:
        parser.error("Supply --counts or --prepared")
    result = run(counts, args.out, controller=args.controller, signal_plan=plan, pedestrian_plan=pedestrian_plan,
                 pedestrian_directions=directions, reward_profile=args.reward_profile, seed=args.seed)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["validation_errors"] else 0)
