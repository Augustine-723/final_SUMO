"""Run one isolated local job. JSON lines form the replay and audit trail."""

import json
import sys
from pathlib import Path

import torch
from control_features import StudyEnv
from control_models import MODELS, RULES, archived, decide, train
from control_trial import protect
from nchu_test_policies import profile_file
from residual import BASE, WEIGHTS, dispatch
from trend_policy import ClearanceEnv, choose, load_controller


def variants(config):
    for method in config["methods"]:
        if config["point"] == "study" and method in MODELS:
            for key, caption in [
                ("final", "最終"),
                ("best", "最佳"),
                ("guard", "最佳＋排隊修正"),
            ]:
                yield method, key, f"{method} · {caption}"
        else:
            yield method, config["point"], method


def replay(path, config, emit):
    counts = path / "demand.csv"
    if not counts.exists():
        counts = profile_file(config["profile"], path)
    geometry = path / "geometry.csv"
    paired = None
    for name, variant, label in variants(config):
        interventions = 0
        model = None
        clearance = variant == "clearance"
        if clearance:
            model = load_controller(name, config["seed"])
        elif name in MODELS:
            run = config["runs"].get(name)
            point = "best" if variant == "guard" else variant
            if run:
                if point == "midpoint":
                    raise ValueError("midpoint 僅適用 Phase 6")
                checkpoint = path.parent / run / (point + ".zip")
            else:
                checkpoint = archived(name, config["seed"], path, point)
            model = MODELS[name].load(checkpoint, device="cpu")
        elif name in WEIGHTS:
            model = json.loads((BASE / f"{name}-{config['seed']}.json").read_text())
        elif name == "Trend":
            model = {}
        elif name not in RULES:
            raise ValueError(name)
        torch.manual_seed(config["rng"])
        options = {}
        if name in MODELS and config["runs"].get(name):
            options = json.loads(
                (path.parent / config["runs"][name] / "config.json").read_text()
            ).get("features", {})
        env = (
            ClearanceEnv(counts)
            if clearance
            else StudyEnv(
                counts,
                geometry if geometry.exists() else None,
                extended=options.get("extended", False),
                balanced=options.get("balanced", False),
                exclusive=config.get("features", {}).get("exclusive", False),
            )
        )
        try:
            obs, meta = env.reset(seed=config["traffic"])
            if paired and paired != meta["route_sha256"]:
                raise ValueError("Unpaired routes")
            paired = meta["route_sha256"]
            conn = env.conn
            center = conn.junction.getPosition("gate")
            roads = [
                conn.lane.getShape(i)
                for i in conn.lane.getIDList()
                if not i.startswith(":")
            ]
            emit(method=label, center=center, roads=roads, horizon=env.horizon, **meta)
            while True:
                mask = env.action_masks().tolist()
                state = None
                if clearance:
                    requested, action, eligible = choose(name, env, obs, model)
                    prob = None
                    state = "eligible" if eligible else None
                    interventions += int(action != requested)
                elif name in WEIGHTS or name == "Trend":
                    requested, action, state = dispatch(env, name, model)
                    prob = None
                    interventions += int(action != requested)
                else:
                    action, prob = decide(name, env, obs, model, config["sample"])
                    requested = action
                if variant == "guard":
                    action = protect(action, env.queues, mask)
                    interventions += int(action != requested)
                before = env.signal.phase
                queues = env.queues.copy()
                obs, reward, term, trunc, info = env.step(action)
                points = []
                if env.conn:
                    for domain in [conn.vehicle, conn.person]:
                        for uid in domain.getIDList():
                            x, y = domain.getPosition(uid)
                            points.append([round(x, 1), round(y, 1), uid.split("_")[0]])
                emit(
                    method=label,
                    time=env.time,
                    walk=getattr(env.signal, "walk", 0),
                    before=before,
                    phase=env.signal.phase,
                    elapsed=env.signal.elapsed,
                    queues=queues,
                    after=env.queues,
                    action=action,
                    requested=requested,
                    residual_state=state,
                    probability=prob,
                    mask=mask,
                    reward=reward,
                    points=points,
                )
                if term or trunc:
                    if clearance:
                        info["extra"] = env.signal.extra
                    emit(method=label, interventions=interventions, result=info)
                    break
        finally:
            env.close()


def main(path):
    torch.set_num_threads(1)
    config = json.loads((path / "config.json").read_text())
    with (path / "events.jsonl").open("w", buffering=1) as stream:

        def emit(**event):
            print(json.dumps(event, ensure_ascii=False), file=stream)

        if config["mode"] == "train":
            train(
                config["methods"][0],
                config["seed"],
                config["episodes"],
                path,
                emit,
                config.get("features"),
            )
        else:
            replay(path, config, emit)
    (path / "done").touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
