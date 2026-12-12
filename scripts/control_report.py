"""Audit paired demand and calculate profile-level metrics on equal-weight traffic seeds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONF = json.loads((ROOT / "configs/phase7.json").read_text())
RULES = ("Fixed", "Queue", "MaxPressure")
LEARN = ("DQN", "DoubleDQN", "PPO", "MaskablePPO")


def summarize(rows, count):
    cases = defaultdict(dict)
    expected = {(name, "") for name in RULES} | {
        (name, str(s)) for name in LEARN for s in CONF["models"]
    }
    for row in rows:
        group = cases[row["profile"], int(row["traffic_seed"])]
        key = row["method"], row["seed"]
        if key in group:
            raise ValueError("Duplicate model in case")
        group[key] = row
    start = CONF["traffic_seed_first"]
    seeds = range(start, start + count)
    if set(cases) != {(p, s) for p in CONF["profiles"] for s in seeds}:
        raise ValueError("Incomplete profiles or traffic seeds")
    for (profile, _), group in cases.items():
        if (
            set(group) != expected
            or len({r["route_sha256"] for r in group.values()}) != 1
        ):
            raise ValueError("Unpaired matrix")
        spec = CONF["profiles"][profile]
        for row in group.values():
            if (
                int(row["vehicle_arrivals"]) + int(row["unfinished_vehicles"])
                != sum(map(sum, spec["vehicles"]))
                or int(row["pedestrian_arrivals"]) + int(row["unfinished_pedestrians"])
                != 4 * sum(spec["walkers"])
                or int(row["seconds"]) != 2700
            ):
                raise ValueError("Demand accounting or horizon mismatch")
    rng = np.random.default_rng(42)
    summary = []
    for p in CONF["profiles"]:
        for name in RULES + LEARN:
            group = [
                [r for (method, _), r in cases[p, s].items() if method == name]
                for s in seeds
            ]

            def values(field, group=group):
                return np.array(
                    [mean(float(r[field]) for r in items) for items in group]
                )

            wait = values("mean_vehicle_wait_s")
            diff = wait - np.array(
                [float(cases[p, s]["Queue", ""]["mean_vehicle_wait_s"]) for s in seeds]
            )
            lo, hi = np.quantile(
                rng.choice(diff, (10000, count)).mean(axis=1), [0.025, 0.975]
            )
            summary.append(
                {
                    "profile": p,
                    "method": name,
                    "traffic_seeds": count,
                    "runs": sum(map(len, group)),
                    "wait_s": wait.mean(),
                    "ped_s": values("mean_pedestrian_wait_s").mean(),
                    "queue": values("mean_total_queue").mean(),
                    "delta_s": diff.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "unfinished_per_run": values("unfinished_vehicles").mean(),
                    "teleports_per_run": values("vehicle_teleports").mean(),
                    "collisions_per_run": values("collisions").mean(),
                }
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("--count", type=int, default=20, choices=range(1, 21))
    args = parser.parse_args()
    with args.episodes.open() as f:
        summary = summarize(csv.DictReader(f), args.count)
    with args.episodes.with_name("summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        out.writeheader()
        out.writerows(summary)
