"""Paired checkpoint comparisons. Resample traffic seeds, keeping all methods together."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONF = json.loads((ROOT / "configs/phase7.json").read_text())
MODELS = ROOT / "experiments/control/models"
ALGS = ("DoubleDQN", "MaskablePPO")
VARIANTS = ("final", "best", "guard")
SEEDS = range(901, 906)


def audit(rows):
    hashes = json.loads((MODELS / "hashes.json").read_text())
    cases = defaultdict(dict)
    keys = {("Queue", "", "rule")} | {
        (m, str(s), v) for m in ALGS for s in CONF["models"] for v in VARIANTS
    }
    for r in rows:
        profile = r["profile"]
        case = cases[profile, int(r["traffic_seed"])]
        key = r["method"], r["seed"], r["variant"]
        if key not in keys or key in case:
            raise ValueError("Unexpected policy or duplicate")
        name, seed, variant = key
        sha = (
            ""
            if name == "Queue"
            else hashes[f"{name}-{seed}" + ("" if variant == "final" else "-best")]
        )
        cfg = CONF["profiles"][profile]
        if (
            r["model_sha256"] != sha
            or int(r["seconds"]) != 2700
            or int(r["vehicle_arrivals"]) + int(r["unfinished_vehicles"])
            != sum(map(sum, cfg["vehicles"]))
            or int(r["pedestrian_arrivals"]) + int(r["unfinished_pedestrians"])
            != 4 * sum(cfg["walkers"])
            or not 0 <= int(r["overrides"]) <= (540 if variant == "guard" else 0)
        ):
            raise ValueError("Model hash, horizon, demand or decision count mismatch")
        case[key] = r
    if set(cases) != {(p, t) for p in CONF["profiles"] for t in SEEDS}:
        raise ValueError("Incomplete demand profiles")
    for case in cases.values():
        if set(case) != keys or len({r["route_sha256"] for r in case.values()}) != 1:
            raise ValueError("Unpaired case")
    return cases


def report(rows):
    cases = audit(rows)
    output = []
    # Enumerate all 5^5 bootstrap draws rather than estimating percentiles via Monte Carlo.
    indices = np.indices((5,) * 5).reshape(5, -1).T
    for profile in ["all", *CONF["profiles"]]:
        profiles = list(CONF["profiles"]) if profile == "all" else [profile]
        for model in ALGS:
            for seed in ["all", *map(str, CONF["models"])]:
                seeds = list(map(str, CONF["models"])) if seed == "all" else [seed]
                waits = {}
                for variant in ("rule", *VARIANTS):
                    keys = (
                        [("Queue", "", "rule")]
                        if variant == "rule"
                        else [(model, s, variant) for s in seeds]
                    )
                    groups = [
                        [cases[p, t][key] for p in profiles for key in keys]
                        for t in SEEDS
                    ]
                    rs = [r for group in groups for r in group]
                    w = np.array(
                        [
                            mean(float(r["mean_vehicle_wait_s"]) for r in g)
                            for g in groups
                        ]
                    )
                    waits[variant] = w
                    ref = {
                        "rule": "rule",
                        "final": "rule",
                        "best": "final",
                        "guard": "best",
                    }[variant]
                    d = w - waits[ref]
                    lo, hi = np.quantile(d[indices].mean(axis=1), [0.025, 0.975])
                    output.append(
                        {
                            "profile": profile,
                            "model": model,
                            "seed": seed,
                            "variant": variant,
                            "runs": len(rs),
                            "wait": w.mean(),
                            "ped": mean(float(r["mean_pedestrian_wait_s"]) for r in rs),
                            "queue": mean(float(r["mean_total_queue"]) for r in rs),
                            "incomplete": sum(
                                int(r["unfinished_vehicles"]) for r in rs
                            ),
                            "teleports": sum(int(r["vehicle_teleports"]) for r in rs),
                            "collisions": sum(int(r["collisions"]) for r in rs),
                            "overrides": mean(int(r["overrides"]) for r in rs)
                            / 540
                            * 100,
                            "reference": ref,
                            "delta": d.mean(),
                            "low": lo,
                            "high": hi,
                            "vs_queue": (w - waits["rule"]).mean(),
                        }
                    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    args = parser.parse_args()
    with args.episodes.open() as f:
        out = report(csv.DictReader(f))
    with args.episodes.with_name("summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
