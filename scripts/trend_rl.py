"""Collect shared trajectories, train masked residual DDQN and run paired evaluation."""

import csv
import random
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import libsumo
import nchu_env
import numpy as np
import torch
from nchu_test_policies import CONF, profile_file
from nchu_train import save_csv
from torch import nn
from trend_policy import ROOT, SEEDS, ClearanceEnv, load_policy, state

BASE = list(CONF["profiles"])
EXTRA = {
    "surge": {"vehicles": [[16] * 4, [90] * 4], "walkers": [6, 24]},
    "motorcycles": {"vehicles": [[60] * 4, [65] * 4], "walkers": [16, 18]},
    "capacity": {"vehicles": [[38, 80, 38, 44], [40, 90, 40, 50]], "walkers": [14, 18]},
}


class Backend:
    @staticmethod
    def start(args, label):
        libsumo.start(args)

    @staticmethod
    def getConnection(label):
        return libsumo


def episode(profile, seed, method, policy=None):
    rng = random.Random(seed)
    nchu_env.traci = Backend
    CONF["profiles"].update(EXTRA)
    with TemporaryDirectory() as tmp:
        counts = profile_file(profile, Path(tmp))
        if profile == "motorcycles":
            with counts.open() as f:
                rows = list(csv.DictReader(f))
            cars = {
                (r["start"], r["arm"], r["exit"]): int(r["count"])
                for r in rows
                if r["mode"] == "car"
            }
            for r in rows:
                if r["mode"] == "car":
                    r["count"] = 0
                elif r["mode"] == "motorcycle":
                    r["count"] = int(r["count"]) + cars[r["start"], r["arm"], r["exit"]]
            save_csv(counts, rows)
        env = ClearanceEnv(counts)
        samples = []
        trace = []
        eligible = changes = 0
        try:
            obs, _ = env.reset(seed=seed)
            if profile == "capacity":
                env.conn.edge.setMaxSpeed("W_out", 3.0)
            while True:
                queue, prior, x, allowed = state(env, obs)
                flip = False
                if allowed:
                    eligible += 1
                    if method == "log":
                        flip = rng.random() < 0.3
                    elif policy is not None:
                        flip = policy(x)
                action = queue if method == "Queue" else prior ^ int(flip)
                changes += int(flip)
                if (
                    seed == 1901
                    and profile == "reversal"
                    and method in ("Queue", "Trend", "Residual300")
                ):
                    trace.append(
                        [env.time, *env.queues, env.signal.phase, prior, action]
                    )
                before = env.stops
                ped = sum(env.pedestrian_wait.values())
                obs, r, term, trunc, info = env.step(action)
                if method == "log":
                    cost = (
                        -r
                        + 0.5 * (env.stops - before)
                        + 0.25 * (sum(env.pedestrian_wait.values()) - ped)
                    )
                    samples.append([*x, int(flip), cost])
                if term or trunc:
                    if trace:
                        np.savetxt(
                            ROOT / f"{method}.csv",
                            trace,
                            fmt="%d",
                            delimiter=",",
                            header="time,N,E,S,W,phase,prior,action",
                        )
                    return dict(
                        profile=profile,
                        method=method,
                        eligible=eligible,
                        changes=changes,
                        **info,
                    ), samples
        finally:
            env.close()


def collect(i):
    row, samples = episode(BASE[i % 5], 30001 + i, "log")
    np.save(ROOT / f"logs/{i}.npy", np.array(samples, dtype="f"))
    return row


def fit(job):
    budget, seed, variant = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = torch.from_numpy(
        np.stack([np.load(ROOT / f"logs/{i}.npy") for i in range(budget)])
    )
    if variant == "baseobs":
        data[:, :, 19:24] = 0
    penalty = 0 if variant == "free" else 2
    following = data[:, :, :26].roll(-1, 1).flatten(0, 1)
    mask = torch.ones_like(data[:, :, 0])
    mask[:, -1] = 0
    flat = data.flatten(0, 1)
    online = nn.Sequential(nn.Linear(26, 32), nn.ReLU(), nn.Linear(32, 2))
    target = deepcopy(online)
    opt = torch.optim.Adam(online.parameters(), lr=0.001)
    history = []
    for step in range(1, 3001):
        idx = torch.randint(len(flat), (128,))
        sample = flat[idx]
        with torch.no_grad():
            nxt = following[idx]
            best = online(nxt).argmax(1) * nxt[:, 25].long()
            boot = target(nxt).gather(1, best[:, None]).squeeze(1)
            y = (
                -(sample[:, 27] + penalty * sample[:, 26]) / 20
                + 0.98 * mask.flatten()[idx] * boot
            )
        pred = online(sample[:, :26]).gather(1, sample[:, 26:27].long()).squeeze(1)
        loss = nn.functional.smooth_l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 10)
        opt.step()
        if step % 100 == 0:
            target.load_state_dict(online.state_dict())
            history.append(
                {
                    "variant": variant,
                    "budget": budget,
                    "seed": seed,
                    "step": step,
                    "loss": loss.item(),
                }
            )
    np.savez(
        ROOT / f"{variant}-{budget}-{seed}.npz",
        *[p.detach().numpy() for p in online.parameters()],
    )
    return history


def evaluate(job):
    profile, seed = job
    arms = {"Queue": None, "Trend": None, "Residual300": load_policy()}
    if seed <= 1905:
        arms.update({f"Residual{b}": load_policy(b) for b in (30, 100)})
        arms.update({f"Seed{s}": load_policy(300, [s]) for s in SEEDS})
        arms.update({v: load_policy(300, variant=v) for v in ("free", "baseobs")})
    rows = [episode(profile, seed, m, p)[0] for m, p in arms.items()]
    if len({r["route_sha256"] for r in rows}) != 1:
        raise ValueError("Unpaired routes")
    return rows


if __name__ == "__main__":
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        save_csv(ROOT / "collection.csv", list(pool.map(collect, range(300))))
    jobs = [
        *product([30, 100, 300], SEEDS, ["model"]),
        *product([300], SEEDS, ["free", "baseobs"]),
    ]
    with ProcessPoolExecutor(5) as pool:
        save_csv(ROOT / "training.csv", [r for h in pool.map(fit, jobs) for r in h])
    with ProcessPoolExecutor(8) as pool:
        save_csv(
            ROOT / "episodes.csv",
            [
                r
                for g in pool.map(evaluate, product([*BASE, *EXTRA], range(1901, 1931)))
                for r in g
            ],
        )
