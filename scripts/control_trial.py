"""Fixed paired trial on 25 new traffic draws. One process per concurrent SUMO."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from control_matrix import NEW, digest
from control_models import MODELS, archived, decide
from nchu_env import GateEnv
from nchu_test_policies import CONF, profile_file
from nchu_train import save_csv

SEEDS = range(901, 906)
ARMS = [("Queue", "", "rule")] + list(
    product(NEW, CONF["models"], ("final", "best", "guard"))
)


def protect(action, queues, mask):
    n, e, s, w = queues
    pressure = (e + w, n + s)
    other = 1 - action
    if mask[other] and pressure[other] - pressure[action] >= 4:
        return other
    return action


def simulate(job):
    profile, traffic = job
    torch.set_num_threads(1)
    rows = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        counts = profile_file(profile, folder)
        for name, seed, variant in ARMS:
            model = None
            sha = ""
            if variant != "rule":
                point = "final" if variant == "final" else "best"
                checkpoint = archived(name, seed, folder, point)
                sha = digest(checkpoint)
                model = MODELS[name].load(checkpoint, device="cpu")
            env = GateEnv(counts)
            overrides = 0
            try:
                obs, _ = env.reset(seed=traffic)
                while True:
                    action, _ = decide(name, env, obs, model)
                    if variant == "guard":
                        new = protect(action, env.queues, env.action_masks())
                        overrides += int(new != action)
                        action = new
                    obs, _, term, trunc, info = env.step(action)
                    if term or trunc:
                        rows.append(
                            dict(
                                profile=profile,
                                method=name,
                                seed=seed,
                                variant=variant,
                                overrides=overrides,
                                model_sha256=sha,
                                **info,
                            )
                        )
                        break
            finally:
                env.close()
    if len({r["route_sha256"] for r in rows}) != 1:
        raise ValueError("Unpaired demand")
    return rows


def run(job):
    root, p, t = job
    rows = simulate((p, t))
    (root / f"{p}-{t}.json").write_text(json.dumps(rows))
    print(p, t, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    jobs = [(args.out, p, t) for t in SEEDS for p in CONF["profiles"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    save_csv(args.out / "episodes.csv", rows)
