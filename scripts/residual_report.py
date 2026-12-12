"""Audit the paired residual study and report paired differences by traffic seed."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONF = json.loads((ROOT / "configs/phase7.json").read_text())
METHODS = ("Queue", "Trend", "ResidualQ", "ResidualPed")
SEEDS = range(1001, 1006)


def audit(rows, methods=METHODS, traffic=SEEDS):
    groups = defaultdict(dict)
    expected = {
        (m, s)
        for m in methods
        for s in ([""] if m not in METHODS[2:] else list(map(str, CONF["models"])))
    }
    for r in rows:
        p = r["profile"]
        cfg = CONF["profiles"][p]
        g = groups[p, int(r["traffic_seed"])]
        k = r["method"], r["seed"]
        if k in g or k not in expected:
            raise ValueError("Duplicate or unknown policy")
        if (
            int(r["seconds"]) != 2700
            or int(r["vehicle_arrivals"]) + int(r["unfinished_vehicles"])
            != sum(map(sum, cfg["vehicles"]))
            or int(r["pedestrian_arrivals"]) + int(r["unfinished_pedestrians"])
            != 4 * sum(cfg["walkers"])
            or not 0 <= int(r["changed"]) <= int(r["eligible"]) <= 540
            or (k[0] == "Queue" and int(r["changed"]))
        ):
            raise ValueError("Invalid trial accounting")
        g[k] = r
    if set(groups) != {(p, t) for p in CONF["profiles"] for t in traffic}:
        raise ValueError("Missing scenario")
    for g in groups.values():
        if set(g) != expected or len({r["route_sha256"] for r in g.values()}) != 1:
            raise ValueError("Unpaired demand")
    return groups


def summarize(rows, confirm=False, holdout=False, warmup=False):
    methods = METHODS[:2] if confirm else METHODS
    traffic = range(1201, 1221) if holdout else range(1101, 1121) if confirm else SEEDS
    if warmup:
        methods = (*METHODS[:2], "Warm60")
        traffic = range(1301, 1311)
    groups = audit(rows, methods, traffic)
    indices = (
        np.random.default_rng(42).integers(0, len(traffic), (10000, len(traffic)))
        if confirm or holdout or warmup
        else np.indices((5,) * 5).reshape(5, -1).T
    )
    output = []
    for p in ["all", *CONF["profiles"]]:
        profiles = list(CONF["profiles"]) if p == "all" else [p]
        for seed in (
            ["all"] if confirm or warmup else ["all", *map(str, CONF["models"])]
        ):
            values = {}
            for method in methods:
                blocks = [
                    [
                        r
                        for profile in profiles
                        for (m, s), r in groups[profile, t].items()
                        if method == m and (not s or seed == "all" or s == seed)
                    ]
                    for t in traffic
                ]
                cases = [r for block in blocks for r in block]
                result = {
                    "profile": p,
                    "seed": seed,
                    "method": method,
                    "runs": len(cases),
                }
                for label, field in (
                    ("wait", "mean_vehicle_wait_s"),
                    ("ped", "mean_pedestrian_wait_s"),
                ):
                    arr = np.array(
                        [mean(float(r[field]) for r in block) for block in blocks]
                    )
                    values[method, label] = arr
                    d = arr - values["Queue", label]
                    result[label] = arr.mean()
                    result[label + "_delta"] = d.mean()
                    result[label + "_low"], result[label + "_high"] = np.quantile(
                        d[indices].mean(axis=1), [0.025, 0.975]
                    )
                    if warmup:
                        diff = arr - values.get(("Trend", label), arr)
                        result[label + "_vs_trend"] = (
                            diff.mean() if method == "Warm60" else ""
                        )
                        lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
                        result[label + "_vs_trend_low"] = (
                            lo if method == "Warm60" else ""
                        )
                        result[label + "_vs_trend_high"] = (
                            hi if method == "Warm60" else ""
                        )
                    worst = max(
                        cases,
                        key=lambda r: (
                            float(r[field])
                            - float(
                                groups[r["profile"], int(r["traffic_seed"])][
                                    "Queue", ""
                                ][field]
                            )
                        ),
                    )
                    baseline = groups[worst["profile"], int(worst["traffic_seed"])][
                        "Queue", ""
                    ]
                    result[label + "_worst"] = float(worst[field]) - float(
                        baseline[field]
                    )
                    for field_name in ("profile", "traffic_seed", "seed"):
                        result[label + "_worst_" + field_name] = worst[field_name]
                    result[label + "_wins"] = sum(
                        float(r[field])
                        < float(
                            groups[r["profile"], int(r["traffic_seed"])]["Queue", ""][
                                field
                            ]
                        )
                        for r in cases
                    )
                for key in (
                    "vehicle_teleports",
                    "collisions",
                    "unfinished_vehicles",
                    "unfinished_pedestrians",
                    "changed",
                    "eligible",
                ):
                    result[key] = sum(int(r[key]) for r in cases)
                result["change_pct"] = 100 * result["changed"] / (540 * len(cases))
                output.append(result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--warmup", action="store_true")
    modes.add_argument("--holdout", action="store_true")
    modes.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    with (args.directory / "episodes.csv").open() as f:
        output = summarize(csv.DictReader(f), args.confirm, args.holdout, args.warmup)
    with (args.directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
