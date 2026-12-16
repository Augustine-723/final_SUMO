"""M6 protocol, budget and runtime guards. These functions never train a policy."""
from collections import Counter
from importlib.metadata import version
import math
import platform
import random
import re
import subprocess

from nchu_quality import QUALITY_FIELDS
from nchu_research_metrics import ResearchMetrics
from nchu_simulation_options import WALKINGAREA_DETAIL


def schedule(config, model_seed, episodes):
    rng, sequence = random.Random(model_seed), []
    # Include one extra episode for SB3's automatic reset after terminal steps.
    while len(sequence) <= episodes:
        names = config["train_scenarios"].copy()
        rng.shuffle(names)
        for name in names:
            sequence.append((name, 1_000_000 + model_seed * 10000 + len(sequence)))
    return sequence


def validate_config(config):
    """Reject apparent knobs that the current environment cannot implement."""
    fixed = {"schema_version": 2, "protocol_version": "nchu_m6_v2",
             "algorithms": ["DQN", "PPO"], "training_seeds": [11, 22, 33],
             "simulation_step_s": 0.2, "decision_interval_s": 5,
             "reward_profile": "balanced_wait", "observation_version": "research_v1",
             "torch_threads": 1, "batch_budget_minutes": 60,
             "tuning_trials_per_algorithm": 0}
    fixed["pedestrian_walkingarea_detail"] = WALKINGAREA_DETAIL
    for key, expected in fixed.items():
        if config.get(key) != expected:
            raise ValueError(f"M6 protocol requires {key}={expected!r}")
    for key in ("episodes", "pilot_episodes", "horizon_s"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["horizon_s"] != 2700:
        raise ValueError("M6 demand has 1800 s injection plus 900 s clearance; horizon_s must be 2700")
    for prefix in ("train", "validation", "test"):
        names = config[f"{prefix}_scenarios"]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{prefix} scenarios must be nonempty and unique")
    if config["episodes"] % len(config["train_scenarios"]):
        raise ValueError("Training budget must contain complete scenario blocks")
    if set(config["train_scenarios"]) != {"offpeak", "morning", "evening"}:
        raise ValueError("M6 training scenarios must be offpeak, morning and evening")
    if set(config["validation_scenarios"]) != set(config["train_scenarios"]):
        raise ValueError("Validation must cover every training scenario")
    if not set(config["train_scenarios"]) <= set(config["test_scenarios"]):
        raise ValueError("Final tests must include the trained scenario families")
    validation, test = config["validation_traffic_seeds"], config["test_traffic_seeds"]
    for seeds in (validation, test):
        if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(seeds) != len(set(seeds)):
            raise ValueError("Traffic seeds must be unique nonnegative integers")
    training = {s for seed in config["training_seeds"]
                for _, s in schedule(config, seed, config["episodes"])[:config["episodes"]]}
    if set(validation) & set(test) or training & (set(validation) | set(test)):
        raise ValueError("Training, validation and final traffic seeds must be disjoint")
    candidates = config["validation_checkpoints"]
    if (not candidates or candidates != sorted(set(candidates))
            or any(type(e) is not int or not 0 < e <= config["episodes"] for e in candidates)):
        raise ValueError("Validation checkpoints must be unique completed episode indices")
    decisions = config["horizon_s"] // config["decision_interval_s"]
    ppo, dqn = config["PPO"], config["DQN"]
    if (ppo["n_steps"] <= 1 or ppo["batch_size"] <= 1
            or decisions % ppo["n_steps"] or ppo["n_steps"] % ppo["batch_size"]):
        raise ValueError("PPO rollout and minibatches must divide a full episode without overshoot")
    if dqn["train_freq"] <= 0 or decisions % dqn["train_freq"]:
        raise ValueError("DQN train_freq must divide a full episode without overshoot")
    return decisions


def protocol(config):
    decisions = validate_config(config)
    schedules = {str(seed): [{"episode": i + 1, "scenario": name, "traffic_seed": traffic}
                            for i, (name, traffic) in enumerate(schedule(config, seed, config["episodes"])[:config["episodes"]])]
                 for seed in config["training_seeds"]}
    return {
        "protocol_version": config["protocol_version"], "basis": "synthetic",
        "observation": {"version": config["observation_version"], "size": 65,
            "names": ResearchMetrics.observation_names(), "dtype": "float32", "clip": [0, 1],
            "normalization": {"queue_vehicles_pending": "per-arm storage proxy from generated incoming lanes",
                "passenger_lane_storage_m": 7.5, "motorcycle_only_lane_storage_m": 3.5,
                "waiting_service_age_and_stage_s": 120, "pedestrian_queue": 20,
                "episode_time_s": config["horizon_s"]},
            "limitations": "Simulation-wide detection assumption; saturated values clip at 1; not calibrated sensor capacities."},
        "actions": {"0": "request EW vehicle service", "1": "request NS vehicle service"},
        "control": {"decision_interval_s": 5, "simulation_step_s": 0.2,
            "pedestrian_walkingarea_detail": WALKINGAREA_DETAIL,
            "pedestrian_path_assumption": "Smooth walking-area interpolation; default striping interactions and jam thresholds retained.",
            "minimum_nominal_green_s": 10, "maximum_nominal_green_s": 45,
            "nominal_clearance_stage_s": 5, "minimum_yellow_s": 3, "minimum_all_red_s": 2,
            "pedestrians": "Independent synthetic timeline; conflict and clearance interlocks may delay service.",
            "parking": "No dedicated light; E follows EW, W/N follow NS; P->S prohibited; normal yielding retained.",
            "waiting_policy": "approach", "collision_checks": True,
            "limitation": "Nominal green limits do not bound actual service delay under interlocks; all times are engineering assumptions."},
        "reward": {"profile": "balanced_wait", "formula": "-(vehicle_stopped_s + departure_delay_s + pedestrian_wait_s)",
            "weights": {"vehicle_stopped_s": 1, "departure_delay_s": 1, "pedestrian_wait_s": 1,
                        "actual_switches": 0, "fairness_overtime": 0},
            "sample_interval_s": 0.2, "stopped_speed_below_m_s": 0.1,
            "vehicle_scope": "All inserted cars/motorcycles, including internal roads and P; pre-insertion delay counted separately.",
            "pedestrian_scope": "Stopped time before first crossing entry; in-crossing stalls remain diagnostics.",
            "limitations": "One vehicle-second and one person-second have equal cost; occupancy, overt fairness and adaptive weights are not modeled."},
        "quality_required_zero": list(QUALITY_FIELDS),
        "budget": {"decisions_per_episode": decisions, "episodes_per_model": config["episodes"],
            "decisions_per_model": decisions * config["episodes"],
            "formal_models": len(config["algorithms"]) * len(config["training_seeds"]),
            "total_formal_decisions": decisions * config["episodes"] * len(config["algorithms"]) * len(config["training_seeds"]),
            "pilot_episodes_per_algorithm": config["pilot_episodes"], "pilots_excluded_from_formal_budget": True,
            "max_batch_minutes": config["batch_budget_minutes"], "tuning_trials_per_algorithm": 0},
        "training_schedule_shared_by_algorithms": schedules,
        "scenario_episodes_per_model": dict(Counter(row["scenario"] for row in schedules[str(config["training_seeds"][0])])),
        "selection": {"traffic_seeds": config["validation_traffic_seeds"],
            "episodes": config["validation_checkpoints"], "metric": "maximum mean balanced_wait return across all validation cases",
            "tie_break": "earlier episode", "invalid_checkpoint": "exclude if any validation case fails shared quality checks",
            "final_test_may_select_or_tune": False},
        "final_test": {"scenarios": config["test_scenarios"], "traffic_seeds": config["test_traffic_seeds"],
            "rl_cases": len(config["algorithms"]) * len(config["training_seeds"]) * len(config["test_scenarios"]) * len(config["test_traffic_seeds"]),
            "baseline_cases": 3 * len(config["test_scenarios"]) * len(config["test_traffic_seeds"]),
            "baselines": ["synthetic replay", "assumed fixed", "queue actuated"],
            "inference": "deterministic", "pairing": "identical route hash, traffic seed, horizon and pedestrian timeline per case",
            "field_timing_available": False},
        "resume": {"boundary": "completed episode after gradient updates", "partial_episode": "discard and replay from previous checkpoint",
            "saved": ["policy", "optimizer", "DQN replay", "Python/NumPy/Torch RNG", "whole-study progress schedule"],
            "version_policy": "exact frozen runtime versions and platform; no v3 resume into v4"},
    }


def runtime_snapshot():
    binaries = {}
    for command in ("sumo", "netconvert"):
        banner = subprocess.check_output([command, "--version"], text=True)
        match = re.search(r"\b(\d+\.\d+\.\d+)\b", banner)
        if not match:
            raise ValueError(f"Cannot identify {command} version")
        binaries[command] = match.group(1)
    return {"python": platform.python_version(), "platform": platform.system(),
            "machine": platform.machine(), "binaries": binaries,
            "packages": {p: version(p) for p in ("torch", "stable-baselines3", "gymnasium", "numpy", "traci", "sumolib")}}


def check_runtime(config, current, frozen=None):
    required = config["required_versions"]
    for command, actual in current["binaries"].items():
        if actual != required[command]:
            raise ValueError(f"Runtime {command}: expected {required[command]}, got {actual}")
    for package, actual in current["packages"].items():
        key = "torch_" + config["device"] if package == "torch" else package
        if actual != required[key]:
            raise ValueError(f"Runtime {package}: expected {required[key]}, got {actual}")
    if frozen is not None and current != frozen:
        raise ValueError("Runtime differs from frozen study (Python/package/binary/platform); use the original environment or prepare a new study")


def checked_budget(minutes, maximum=60):
    if not math.isfinite(minutes) or not 0 < minutes <= maximum:
        raise ValueError(f"Batch budget must be finite and in (0, {maximum}] minutes")
    return minutes * 60
