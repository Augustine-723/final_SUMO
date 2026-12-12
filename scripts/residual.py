"""Residual tabular semi-Markov Q-learning over the Queue controller."""

import json
import random

from nchu_demand import ROOT
from nchu_env import GateEnv

BASE = ROOT / "experiments/residual"
WEIGHTS = {"ResidualQ": 0.0, "ResidualPed": 0.5}
GAMMA = 0.98


def groups(values):
    n, e, s, w = values
    return e + w, n + s


def proposal(env):
    current = env.signal.phase // 4
    other = 1 - current
    q = groups(env.queues)
    gap = q[other] - q[current]
    base = other if gap > 0 else current
    if abs(gap) > 1 or not all(env.action_masks()):
        return base, None
    counts = groups(env.vehicles)
    moving = counts[other] - counts[current] - gap
    trend = int(moving > 0) - int(moving < 0)
    key = f"{gap}:{trend}:{int(env.signal.elapsed >= 20)}:{int(sum(q) > 1)}"
    return base, key


def inference(env, model):
    base, key = proposal(env)
    row = model.get(key)
    flip = row is not None and min(row["visits"]) >= 4 and row["q"][1] > row["q"][0]
    return base, 1 - base if flip else base, key


def dispatch(env, name, model):
    base, action, key = inference(env, model)
    if name == "Trend" and key and key.startswith("0:1:"):
        action = 1 - base
    return base, action, key


def update(row, action, reward, discount, bootstrap):
    row["visits"][action] += 1
    alpha = max(0.05, 1 / row["visits"][action] ** 0.6)
    row["q"][action] += alpha * (reward + discount * bootstrap - row["q"][action])


def learn_episode(env, seed, model, rng, epsilon, weight):
    env.reset(seed=seed)
    pending = None
    reward, discount = 0.0, 1.0
    cost = 0
    decisions = 0
    old_wait = 0
    while True:
        base, key = proposal(env)
        if key is not None:
            row = model.setdefault(key, {"q": [0.0, 0.0], "visits": [0, 0]})
            if pending:
                update(*pending, reward, discount, max(row["q"]))
            flip = (
                rng.randrange(2)
                if rng.random() < epsilon
                else int(row["q"][1] > row["q"][0])
            )
            pending = (row, flip)
            reward, discount = 0.0, 1.0
            decisions += 1
            base ^= flip
        _, r, term, trunc, info = env.step(base)
        wait = sum(env.pedestrian_wait.values())
        r -= weight * (wait - old_wait)
        old_wait = wait
        cost += r
        if pending:
            reward += discount * r
            discount *= GAMMA
        if term or trunc:
            if pending:
                update(*pending, reward, discount, 0.0)
            return dict(decisions=decisions, training_return=cost, **info)


def fit(job):
    from nchu_train import CONFIG, DATA, save_csv, schedule

    out, name, seed = job
    conf = json.loads(CONFIG.read_text())
    rng = random.Random(seed)
    model = {}
    history = []
    episodes = conf["episodes"]
    for i, (scenario, traffic) in enumerate(
        schedule(conf, seed, episodes)[:episodes], 1
    ):
        env = GateEnv(DATA / scenario)
        try:
            metrics = learn_episode(
                env,
                traffic,
                model,
                rng,
                0.50 - 0.45 * (i - 1) / (episodes - 1),
                WEIGHTS[name],
            )
        finally:
            env.close()
        history.append(dict(episode=i, scenario=scenario, **metrics))
        if i % 5 == 0:
            print(name, seed, i, flush=True)
    (out / f"{name}-{seed}.json").write_text(
        json.dumps(model, sort_keys=True, indent=2) + "\n"
    )
    save_csv(out / f"{name}-{seed}.csv", history)
