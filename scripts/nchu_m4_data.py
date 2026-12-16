"""Frozen, portable M4 scenario bundles. All generated demand is synthetic."""
import copy
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nchu_demand import ARMS, FIELDS, ROOT, load_counts
from nchu_synthetic_research import create
from nchu_signal_plan import SignalPlan
from nchu_protocol import protocol, validate_config, runtime_snapshot, check_runtime

SOURCE_FILES = ["scripts/nchu_env.py", "scripts/nchu_signal_plan.py", "scripts/nchu_research_metrics.py",
                "scripts/nchu_demand.py", "scripts/nchu_parking.py", "scripts/nchu_scenario.py",
                "scripts/nchu_m4_data.py", "scripts/nchu_m4_core.py", "scripts/nchu_m4.py",
                "scripts/nchu_control.py", "scripts/nchu_quality.py",
                "scripts/nchu_m7.py", "scripts/nchu_m7_lock.py",
                "scripts/nchu_simulation_options.py",
                "scripts/nchu_protocol.py", "scripts/nchu_m6_audit.py", "scripts/nchu_synthetic_research.py", "scripts/nchu_m4_results.py",
                "requirements-m4-runtime.txt", "requirements-m4-cpu.txt", "requirements-m4-gpu.txt",
                "sumo/nchu/geometry.csv", "sumo/nchu/layout.json", "configs/m4.json"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(root, device="cpu"):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty experiment directory; frozen studies are never overwritten")
    config = json.loads((ROOT / "configs/m4.json").read_text())
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    config["device"] = device
    validate_config(config)
    runtime = runtime_snapshot()
    check_runtime(config, runtime)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "protocol.json", protocol(config))
    atomic_json(root / "runtime.json", runtime)
    profiles = {
        "offpeak": ([[18, 20, 8, 20], [22, 24, 12, 24]], [4, 5], [2, 2]),
        "morning": ([[42, 38, 12, 40], [46, 42, 16, 44]], [12, 18], [4, 4]),
        "evening": ([[25, 42, 34, 45], [29, 46, 38, 49]], [16, 12], [5, 5]),
        "directional": ([[18, 90, 18, 20], [20, 96, 20, 24]], [12, 16], [4, 4]),
        "reversal": ([[74, 18, 18, 18], [16, 18, 82, 18]], [12, 16], [4, 4]),
        "pedestrian_parking_peak": ([[48]*4, [52]*4], [36, 48], [12, 16])}
    with TemporaryDirectory() as temporary:
        create(Path(temporary) / "fixture")
        prototype = json.loads((Path(temporary) / "fixture/prepared/signal_plan.json").read_text())
    first_cycle = [e for e in prototype["events"] if e["elapsed_s"] < 60]
    plan = copy.deepcopy(prototype)
    plan.update(session_id="m4_synthetic_async_v1", source="synthetic:m4_independent_pedestrian_plan_v1",
                duration_s=config["horizon_s"])
    plan["events"] = []
    last = {}
    for base in range(0, config["horizon_s"], 60):
        for event in first_cycle:
            if last.get(event["signal_id"]) == event["state"]:
                continue
            last[event["signal_id"]] = event["state"]
            plan["events"].append({**event, "elapsed_s": base + event["elapsed_s"]})
    SignalPlan(plan)
    scenarios = {}
    for name, (volumes, walkers, parking) in profiles.items():
        folder = root / "data" / name
        folder.mkdir(parents=True)
        directions = []
        with (folder / "counts.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            for slot, per_arm in enumerate(volumes):
                def row(a, b, mode, n):
                    writer.writerow(["nchu_gate", "synthetic", f"m4_{name}_v1", "", 900*slot, a, b, mode, n])
                for i, a in enumerate(ARMS):
                    n = per_arm[i]
                    right, through = n//4, n//2
                    for offset, amount in ((3, right), (2, through), (1, n-right-through)):
                        b = ARMS[(i+offset) % 4]
                        row(a, b, "car", amount-amount//3)
                        row(a, b, "motorcycle", amount//3)
                    row(a, a, "pedestrian", walkers[slot])
                    directions.append({"start": slot*900, "arm": a,
                                       "forward": walkers[slot]//2, "reverse": walkers[slot]-walkers[slot]//2})
                    row(a, "P", "motorcycle", parking[slot])
                for b in "EWN":
                    row("P", b, "motorcycle", parking[slot])
        load_counts(folder / "counts.csv")
        atomic_json(folder / "pedestrian_directions.json", directions)
        atomic_json(folder / "signal_plan.json", plan)
        scenarios[name] = {"role": "train" if name in config["train_scenarios"] else "held_out_load",
                           "files": {f: sha(folder / f) for f in ("counts.csv", "pedestrian_directions.json", "signal_plan.json")}}
    sources = {name: sha(ROOT / name) for name in SOURCE_FILES}
    contract = {"schema_version": 2, "basis": "synthetic", "config": config,
                "frozen_files": {f: sha(root / f) for f in ("protocol.json", "runtime.json")},
                "scenarios": scenarios, "source_sha256": sources}
    contract["contract_sha256"] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    atomic_json(root / "experiment.json", contract)
    return contract


def verify(root):
    root = Path(root)
    contract = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    expected = contract["contract_sha256"]
    body = {k: v for k, v in contract.items() if k != "contract_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != expected:
        raise ValueError("Experiment contract changed")
    validate_config(contract["config"])
    for file, digest in contract["frozen_files"].items():
        if sha(root / file) != digest:
            raise ValueError(f"Frozen protocol/runtime changed: {file}")
    for file, digest in contract["source_sha256"].items():
        if sha(ROOT / file) != digest:
            raise ValueError(f"Frozen source changed: {file}. Prepare a new experiment; do not mix versions.")
    for name, spec in contract["scenarios"].items():
        for file, digest in spec["files"].items():
            if sha(root / "data" / name / file) != digest:
                raise ValueError(f"Frozen input changed: {name}/{file}")
    return contract


def verify_runtime(root, contract=None):
    contract = contract or verify(root)
    frozen = json.loads((Path(root) / "runtime.json").read_text(encoding="utf-8"))
    check_runtime(contract["config"], runtime_snapshot(), frozen)
    return frozen


def environment_options(root, scenario):
    folder = Path(root) / "data" / scenario
    config = json.loads((Path(root) / "experiment.json").read_text(encoding="utf-8"))["config"]
    return folder / "counts.csv", {"reward_profile": config["reward_profile"], "observation_version": config["observation_version"],
                                   "horizon_s": config["horizon_s"],
                                   "pedestrian_plan": folder / "signal_plan.json",
                                   "pedestrian_directions": folder / "pedestrian_directions.json"}
