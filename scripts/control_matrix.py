"""Paired seven-controller study. Use archived DQN/PPO and equal-budget new models."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from control_models import MODELS, RULES, archived, decide, train
from nchu_env import GateEnv
from nchu_test_policies import CONF, profile_file
from nchu_train import save_csv

NEW = ("DoubleDQN", "MaskablePPO")


def fit(job):
    root, name, seed = job
    torch.set_num_threads(1)
    folder = root / f"{name}-{seed}"
    folder.mkdir(exist_ok=True)
    marker = folder / "complete"
    if marker.exists():
        if marker.read_text() != digest(folder / "final.zip"):
            raise ValueError("Changed model")
        return
    train(name, seed, 30, folder, lambda **event: print(name, seed, event, flush=True))
    marker.write_text(digest(folder / "final.zip"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(job):
    root, name, seed, cases, bundled = job
    torch.set_num_threads(1)
    folder = root / f"{name}-{seed}"
    folder.mkdir(exist_ok=True)
    model = None
    sha = ""
    if name in MODELS:
        source = (
            folder / "final.zip"
            if name in NEW and not bundled
            else archived(name, seed, folder)
        )
        model = MODELS[name].load(source, device="cpu")
        sha = digest(source)
    for profile, traffic in cases:
        output = folder / f"{profile}-{traffic}.json"
        if output.exists() and json.loads(output.read_text())["model_sha256"] == sha:
            continue
        env = GateEnv(profile_file(profile, folder))
        try:
            obs, _ = env.reset(seed=traffic)
            while True:
                action, _ = decide(name, env, obs, model)
                obs, _, term, trunc, info = env.step(action)
                if term or trunc:
                    row = dict(
                        profile=profile,
                        method=name,
                        seed=seed,
                        model_sha256=sha,
                        **info,
                    )
                    temp = output.with_suffix(".tmp")
                    temp.write_text(json.dumps(row))
                    temp.replace(output)
                    break
        finally:
            env.close()


def main(root, workers, count, bundled=False):
    root.mkdir(parents=True, exist_ok=True)
    seeds = CONF["models"]
    cases = [
        (p, CONF["traffic_seed_first"] + i)
        for i in range(count)
        for p in CONF["profiles"]
    ]
    methods = [(m, "") for m in RULES] + [(m, s) for s in seeds for m in MODELS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [
            pool.submit(fit, (root, m, s)) for m in NEW for s in seeds if not bundled
        ]
        evaluations = [
            pool.submit(evaluate, (root, m, s, cases, bundled))
            for m, s in methods
            if m not in NEW
        ]
        for task in pending:
            task.result()
        evaluations.extend(
            pool.submit(evaluate, (root, m, s, cases, bundled))
            for m, s in methods
            if m in NEW
        )
        for task in evaluations:
            task.result()
    rows = []
    for p, t in cases:
        group = [
            json.loads((root / f"{m}-{s}" / f"{p}-{t}.json").read_text())
            for m, s in methods
        ]
        if len({r["route_sha256"] for r in group}) != 1:
            raise ValueError("Unpaired demand")
        rows.extend(group)
    save_csv(root / "episodes.csv", rows)
    (root / "versions.txt").write_text(
        subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0]
        + "\n"
        + torch.__version__
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--count", type=int, choices=range(1, 21), default=20)
    parser.add_argument(
        "--bundled",
        action="store_true",
        help="Replay saved final weights without retraining",
    )
    args = parser.parse_args()
    main(args.root, args.workers, args.count, args.bundled)
