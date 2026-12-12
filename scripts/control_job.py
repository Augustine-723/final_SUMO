"""Run one isolated local job. JSON lines form the replay and audit trail."""

import json
import sys
from pathlib import Path

import torch
from control_features import StudyEnv
from control_models import MODELS, RULES, archived, decide, train
from nchu_test_policies import profile_file


def replay(path, config, emit):
    counts = path / "demand.csv"
    if not counts.exists():
        counts = profile_file(config["profile"], path)
    geometry = path / "geometry.csv"
    paired = None
    for name in config["methods"]:
        model = None
        if name in MODELS:
            run = config["runs"].get(name)
            point = config["point"]
            if run:
                if point == "midpoint":
                    raise ValueError("midpoint 僅適用 Phase 6")
                checkpoint = path.parent / run / (point + ".zip")
            else:
                checkpoint = archived(name, config["seed"], path, point)
            model = MODELS[name].load(checkpoint, device="cpu")
        elif name not in RULES:
            raise ValueError(name)
        torch.manual_seed(config["rng"])
        options = {}
        if name in MODELS and config["runs"].get(name):
            options = json.loads(
                (path.parent / config["runs"][name] / "config.json").read_text()
            ).get("features", {})
        env = StudyEnv(
            counts,
            geometry if geometry.exists() else None,
            extended=options.get("extended", False),
            balanced=options.get("balanced", False),
            exclusive=config.get("features", {}).get("exclusive", False),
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
            emit(method=name, center=center, roads=roads, horizon=env.horizon, **meta)
            while True:
                action, prob = decide(name, env, obs, model, config["sample"])
                mask = env.action_masks().tolist()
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
                    method=name,
                    time=env.time,
                    walk=getattr(env.signal, "walk", 0),
                    before=before,
                    phase=env.signal.phase,
                    elapsed=env.signal.elapsed,
                    queues=queues,
                    after=env.queues,
                    action=action,
                    probability=prob,
                    mask=mask,
                    reward=reward,
                    points=points,
                )
                if term or trunc:
                    emit(method=name, result=info)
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
