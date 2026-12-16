"""Time-bounded, resumable M4 study. Commands never push or merge Git branches."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time

from nchu_m4_data import atomic_json, prepare, verify, sha
from nchu_protocol import checked_budget


def deadline_from_args(args):
    seconds = checked_budget(args.budget_minutes)
    if args.deadline_utc:
        end = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
        if end.utcoffset() is None:
            raise ValueError("Deadline must have an explicit timezone")
        seconds = min(seconds, (end - datetime.now(timezone.utc)).total_seconds())
    return time.monotonic() + max(0, seconds)


def status(root):
    root = Path(root)
    contract = verify(root)
    rows = []
    for category, seeds in (("pilots", [11]), ("models", contract["config"]["training_seeds"])):
        for algorithm in contract["config"]["algorithms"]:
            for seed in seeds:
                path = root / category / f"{algorithm}-{seed}" / "state.json"
                state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                rows.append({"category": category, "algorithm": algorithm, "seed": seed,
                             "episodes": state.get("completed_episodes", 0),
                             "target": contract["config"]["pilot_episodes" if category == "pilots" else "episodes"],
                             "status": state.get("status", "not_started"),
                             "last_episode_wall_s": state.get("last_episode_wall_s"),
                             "checkpoint": state.get("checkpoint")})
    report = {"updated_utc": datetime.now(timezone.utc).isoformat(),
              "contract_sha256": contract["contract_sha256"], "rows": rows}
    atomic_json(root / "status.json", report)
    return report


def run_training(root, deadline):
    from nchu_m4_core import train_episode, evaluate_episode
    root = Path(root)
    contract = verify(root)
    conf = contract["config"]
    if any(r["status"] == "failed_quality_check" for r in status(root)["rows"]):
        raise RuntimeError("Study has a failed training episode. Inspect evidence; fix and prepare a new experiment instead of retrying blindly.")
    # Pilot checkpoints are independent from formal seeds/budgets.
    for algorithm in conf["algorithms"]:
        while time.monotonic() < deadline:
            report = status(root)
            row = next(r for r in report["rows"] if r["category"] == "pilots" and r["algorithm"] == algorithm)
            if row["episodes"] >= conf["pilot_episodes"]:
                break
            result = train_episode(root, algorithm, 11, deadline, pilot=True)
            if result["completed_episodes"] == row["episodes"]:
                return status(root)
        if time.monotonic() >= deadline:
            return status(root)
        state = json.loads((root / "pilots" / f"{algorithm}-11/state.json").read_text())
        pilot_eval = evaluate_episode(root, root / "pilots" / f"{algorithm}-11" / state["checkpoint"],
                                      algorithm, "offpeak", 101, root / "pilot_validation" / algorithm, deadline)
        if pilot_eval is None:
            return status(root)
        if not pilot_eval["valid"]:
            raise RuntimeError(f"Pilot inference failed quality checks for {algorithm}")
    # Round-robin keeps all six models at similar progress under a wall budget.
    while time.monotonic() < deadline:
        report = status(root)
        incomplete = [r for r in report["rows"] if r["category"] == "models" and r["episodes"] < r["target"]]
        if not incomplete:
            break
        minimum = min(r["episodes"] for r in incomplete)
        for row in [r for r in incomplete if r["episodes"] == minimum]:
            if time.monotonic() >= deadline:
                return status(root)
            result = train_episode(root, row["algorithm"], row["seed"], deadline)
            if result["completed_episodes"] == row["episodes"]:
                return status(root)
    return status(root)


def evaluate(root, deadline, final_test=False):
    from nchu_m4_core import evaluate_episode
    root = Path(root)
    conf = verify(root)["config"]
    if any(r["category"] == "models" and r["episodes"] < r["target"] for r in status(root)["rows"]):
        raise ValueError("Finish all six training budgets before checkpoint selection or final testing")
    if final_test and not (root / "selection.json").exists():
        raise ValueError("Freeze checkpoint selection using validation before touching final tests")
    selection = json.loads((root / "selection.json").read_text()) if final_test else {}
    chosen = {}
    for algorithm in conf["algorithms"]:
        for seed in conf["training_seeds"]:
            model_key = f"{algorithm}-{seed}"
            candidates = [selection[model_key]["episode"]] if final_test else conf["validation_checkpoints"]
            scores = []
            for episode in candidates:
                checkpoint = root / "models" / model_key / "checkpoints" / f"episode_{episode:04}"
                results = []
                names = conf["test_scenarios"] if final_test else conf["validation_scenarios"]
                seeds = conf["test_traffic_seeds"] if final_test else conf["validation_traffic_seeds"]
                for scenario in names:
                    for traffic_seed in seeds:
                        result = evaluate_episode(root, checkpoint, algorithm, scenario, traffic_seed,
                            root / ("test" if final_test else "validation") / model_key / str(episode) / scenario / str(traffic_seed), deadline)
                        if result is None:
                            return {"status": "paused", "stage": "test" if final_test else "validation"}
                        results.append(result)
                if all(r["valid"] for r in results):
                    scores.append({"episode": episode, "mean_return": sum(r["episode_reward"] for r in results)/len(results),
                                   "cases": len(results), "checkpoint_sha256": sha(checkpoint / "model.zip")})
            if not final_test:
                if not scores:
                    raise RuntimeError(f"No admissible validation checkpoint for {model_key}")
                chosen[model_key] = max(scores, key=lambda r: (r["mean_return"], -r["episode"]))
    if not final_test:
        atomic_json(root / "selection.json", chosen)
    return {"status": "complete", "stage": "test" if final_test else "validation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit", "train", "validate", "test", "status"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Frozen at prepare time")
    parser.add_argument("--budget-minutes", type=float, default=60)
    parser.add_argument("--deadline-utc")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.root, args.device)
        import torch
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            gpu = None
        atomic_json(args.root / "hardware.json", {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(), "gpu": gpu,
            "note": "GPU inventory is not a measured GPU training speedup."})
        result = {"status": "prepared", "contract_sha256": result["contract_sha256"], "root": str(args.root)}
    elif args.command == "audit":
        from nchu_m6_audit import audit
        result = audit(args.root)
    elif args.command == "status":
        result = status(args.root)
    elif args.command == "train":
        from nchu_m7_lock import StudyLock
        with StudyLock(args.root):
            active = args.root / "active-run.json"
            if active.exists():
                from nchu_m7 import pid_alive
                reservation = json.loads(active.read_text(encoding="utf-8"))
                if reservation.get("status") == "starting" and pid_alive(reservation.get("pid")):
                    raise RuntimeError("Background worker is starting; use nchu_m7.py status instead of direct train")
            result = run_training(args.root, deadline_from_args(args))
    else:
        result = evaluate(args.root, deadline_from_args(args), final_test=args.command == "test")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
