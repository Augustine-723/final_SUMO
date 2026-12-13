"""Verify V14R paired traffic, then report episode means and seed bootstrap intervals."""

import csv
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1] / "experiments/trend_rl"
with (root / "episodes.csv").open() as f:
    rows = list(csv.DictReader(f))
table = {(r["profile"], int(r["traffic_seed"]), r["method"]): r for r in rows}
profiles = sorted({p for p, s, m in table})
main = ["Queue", "Trend", "Residual300"]
extra = [
    "Residual30",
    "Residual100",
    "free",
    "baseobs",
    *[f"Seed{i * 11}" for i in range(1, 6)],
]
if len(table) != 1080 or len(rows) != 1080 or len(profiles) != 8:
    raise ValueError("Incomplete or duplicate results")
for p in profiles:
    for s in range(1901, 1931):
        group = [table[p, s, m] for m in main + (extra if s <= 1905 else [])]
        if len({r["route_sha256"] for r in group}) != 1 or any(
            r["seconds"] != "2700" or not r["route_sha256"] for r in group
        ):
            raise ValueError((p, s))
print(
    "scope method vehicle_s pedestrian_s delta_vs_Trend CI95_low CI95_high collisions teleports unfinished"
)
for scope, ps, n, methods in [
    ("all", profiles, 30, main),
    ("subset", profiles, 5, main + extra),
    *((p, [p], 30, main) for p in profiles),
]:
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    for m in methods:
        group = [table[p, s, m] for p in ps for s in range(1901, 1901 + n)]

        def waits(method, ps=ps, n=n):
            return np.array(
                [
                    [
                        float(table[p, s, method]["mean_vehicle_wait_s"])
                        for s in range(1901, 1901 + n)
                    ]
                    for p in ps
                ]
            )

        delta = (waits(m) - waits("Trend")).mean(axis=0)
        ci = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
        print(
            scope,
            m,
            *[
                round(x, 3)
                for x in (
                    waits(m).mean(),
                    np.mean([float(r["mean_pedestrian_wait_s"]) for r in group]),
                    delta.mean(),
                    *ci,
                )
            ],
            *[
                sum(int(r[k]) for r in group for k in r if name in k)
                for name in ("collisions", "teleports", "unfinished")
            ],
        )
