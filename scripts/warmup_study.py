"""Compare a fixed startup window against both unchanged rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from nchu_env import GateEnv
from nchu_test_policies import CONF, profile_file
from nchu_train import save_csv
from residual import dispatch


def evaluate(job):
    seed, profile = job
    rows = []
    with TemporaryDirectory() as tmp:
        path = profile_file(profile, Path(tmp))
        for name, start in [("Queue", 2700), ("Trend", 0), ("Warm60", 60)]:
            env = GateEnv(path)
            try:
                env.reset(seed=seed)
                changes = eligible = 0
                while True:
                    base, trend, key = dispatch(env, "Trend", {})
                    eligible += key is not None
                    action = base if env.time < start else trend
                    changes += action != base
                    _, _, term, trunc, info = env.step(action)
                    if term or trunc:
                        rows.append(
                            {
                                "profile": profile,
                                "method": name,
                                "seed": "",
                                "eligible": eligible,
                                "changed": int(changes),
                                **info,
                            }
                        )
                        break
            finally:
                env.close()
    if len({r["route_sha256"] for r in rows}) != 1:
        raise ValueError("Unpaired traffic")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case1203", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    if args.case1203:
        save_csv(args.out / "cases.csv", evaluate((1203, "balanced")))
        raise SystemExit
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = pool.map(evaluate, product(range(1301, 1311), CONF["profiles"]))
        save_csv(args.out / "episodes.csv", [r for group in runs for r in group])
