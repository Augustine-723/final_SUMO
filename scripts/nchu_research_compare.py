"""Paired synthetic/replay baseline comparison without training."""
import argparse
import csv
import json
from pathlib import Path

from nchu_research_run import run


def compare(prepared, out, seeds, *, counts=None, signal_plan=None, pedestrian_directions=None):
    out = Path(out)
    if prepared:
        if any((counts, signal_plan, pedestrian_directions)):
            raise ValueError("Use a prepared directory or explicit files, not both")
        prepared = Path(prepared)
        counts, signal_plan = prepared / "counts.csv", prepared / "signal_plan.json"
        pedestrian_directions = prepared / "pedestrian_directions.json"
    elif counts is None or signal_plan is None:
        raise ValueError("Explicit comparison requires both counts and a signal plan")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply nonempty, unique traffic seeds")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty comparison directory")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        hashes = set()
        for controller in ("replay", "fixed", "actuated"):
            result = run(counts, out / f"{controller}-{seed}", controller=controller,
                         signal_plan=signal_plan if controller == "replay" else None,
                         pedestrian_plan=signal_plan if controller != "replay" else None,
                         pedestrian_directions=pedestrian_directions, seed=seed)
            hashes.add(result["route_sha256"])
            rows.append({"seed": seed, "controller": controller, "signal_basis": result["signal_basis"],
                         "demand_basis": result["demand_basis"],
                         "pedestrian_program_basis": result["pedestrian_program_basis"],
                         "route_sha256": result["route_sha256"],
                         "seconds": result["seconds"], "pedestrian_plan_sha256": result["pedestrian_plan_sha256"],
                         "vehicle_wait_mean_s": result["effective_vehicle_wait"]["mean_s"],
                         "vehicle_wait_p95_s": result["effective_vehicle_wait"]["p95_s"],
                         "pedestrian_wait_mean_s": result["roadside_pedestrian_wait"]["mean_s"],
                         "pedestrian_wait_p95_s": result["roadside_pedestrian_wait"]["p95_s"],
                         "parking_wait_mean_s": result["effective_vehicle_wait_by_origin"]["P"]["mean_s"],
                         "vehicle_arrivals": result["vehicle_arrivals"], "pedestrian_arrivals": result["pedestrian_arrivals"],
                         "unfinished_vehicles": result["unfinished_vehicles"], "unfinished_pedestrians": result["unfinished_pedestrians"],
                         "collisions": result["collisions"], "vehicle_teleports": result["vehicle_teleports"],
                         "pedestrian_teleports": result["pedestrian_teleports"],
                         "emergency_braking": result["emergency_braking"],
                         "safety_intervention_s": result["safety_intervention_s"],
                         "balanced_wait_return": result["episode_reward"],
                         "legacy_queue_return_same_trace": result["legacy_queue_return"],
                         "valid": not result["validation_errors"]})
        if len(hashes) != 1:
            raise RuntimeError("Controllers received different traffic; comparison rejected")
        paired = rows[-3:]
        if len({r["seconds"] for r in paired}) != 1 or len({r["pedestrian_plan_sha256"] for r in paired}) != 1:
            raise RuntimeError("Controllers must use the same horizon and nominal pedestrian program")
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "comparison.json").write_text(json.dumps({"training_performed": False,
        "note": "Paired baseline validation only. Replay basis follows the supplied plan. Safety adjustments are logged. Different reward returns are not comparable scores.",
        "rows": rows}, indent=2) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--signal-plan", type=Path)
    parser.add_argument("--pedestrian-directions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    rows = compare(args.prepared, args.out, args.seeds, counts=args.counts,
                   signal_plan=args.signal_plan, pedestrian_directions=args.pedestrian_directions)
    print(json.dumps(rows, indent=2))
    raise SystemExit(0 if all(r["valid"] for r in rows) else 1)
