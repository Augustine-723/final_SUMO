"""Train independent controllers, then evaluate identical routes for all policies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from control_models import decide
from nchu_env import GateEnv
from nchu_test_policies import CONF, profile_file
from nchu_train import save_csv
from residual import BASE, WEIGHTS, dispatch, fit

SEEDS = range(1001, 1006)
ARMS = [("Queue", ""), ("Trend", "")] + list(product(WEIGHTS, CONF["models"]))


def evaluate(job):
    root, p, t, confirm = job
    rows = []
    with TemporaryDirectory() as tmp:
        path = profile_file(p, Path(tmp))
        for method, seed in ARMS[:2] if confirm else ARMS:
            model = (
                json.loads((root / f"{method}-{seed}.json").read_text()) if seed else {}
            )
            env = GateEnv(path)
            changed = eligible = 0
            try:
                obs, _ = env.reset(seed=t)
                while True:
                    base, action, key = dispatch(env, method, model)
                    if method == "Queue":
                        action, _ = decide("Queue", env, obs)
                        if action != base:
                            raise ValueError("Queue baseline mismatch")
                    eligible += int(key is not None)
                    changed += int(action != base)
                    obs, _, term, trunc, info = env.step(action)
                    if term or trunc:
                        rows.append(
                            dict(
                                profile=p,
                                method=method,
                                seed=seed,
                                eligible=eligible,
                                changed=changed,
                                **info,
                            )
                        )
                        break
            finally:
                env.close()
    if len({r["route_sha256"] for r in rows}) != 1:
        raise ValueError("Pairing error")
    print(p, t, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--holdout",
        action="store_true",
        help="Replay the frozen six Q tables and both rules on 1201–1220",
    )
    modes.add_argument(
        "--confirm",
        action="store_true",
        help="Independent paired Queue and Trend confirmation",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.confirm and not args.holdout:
            list(
                pool.map(
                    fit, [(args.out, m, s) for m, s in product(WEIGHTS, CONF["models"])]
                )
            )
        jobs = [
            (BASE if args.holdout else args.out, p, t, args.confirm)
            for t in (
                range(1201, 1221)
                if args.holdout
                else range(1101, 1121)
                if args.confirm
                else SEEDS
            )
            for p in CONF["profiles"]
        ]
        rows = []
        for group in pool.map(evaluate, jobs):
            rows.extend(group)
            save_csv(args.out / "partial.csv", rows)
    (args.out / "partial.csv").replace(args.out / "episodes.csv")
