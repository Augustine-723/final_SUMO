"""Recovered V14 clearance and residual policies."""

import hashlib
import json
from pathlib import Path

import numpy as np
import traci.constants as tc
from control_models import DoubleDQN, decide
from gymnasium.spaces import Box
from nchu_env import GateEnv, Signal
from residual import dispatch

ROOT = Path(__file__).resolve().parents[1] / "experiments/trend_rl"
SEEDS = (11, 22, 33, 44, 55)


class Clearance(Signal):
    def __init__(self, net):
        super().__init__(net)
        self.internal = [
            e.get("id")
            for e in net.findall("edge[@function='internal']")
            if e.get("id").startswith(":gate_")
        ]
        self.extra = 0
        self.inside = 0

    def advance(self, action, occupied):
        hold = self.phase % 4 == 3 and 2 <= self.elapsed < 12 and self.inside > 0
        self.extra += int(hold and not occupied)
        return super().advance(action, occupied or hold)


class ClearanceEnv(GateEnv):
    signal_type = Clearance
    extended = True

    def __init__(self, counts):
        super().__init__(counts)
        self.observation_space = Box(0, 1, (24,), dtype=np.float32)

    def reset(self, **kwargs):
        self.exits = [0] * 4
        self.stops = 0
        result = super().reset(**kwargs)
        for edge in self.signal.internal:
            self.conn.edge.subscribe(
                edge, [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
            )
        for arm in "NESW":
            self.conn.edge.subscribe(arm + "_out", [tc.LAST_STEP_VEHICLE_NUMBER])
        return result

    def after_second(self, edges):
        self.signal.inside = sum(
            edges[e][tc.LAST_STEP_VEHICLE_NUMBER] for e in self.signal.internal
        )
        self.stops += sum(
            edges[e][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for e in self.signal.internal
        )
        self.exits = [edges[a + "_out"][tc.LAST_STEP_VEHICLE_NUMBER] for a in "NESW"]

    def observation(self):
        return np.r_[
            super().observation(),
            np.minimum(np.array([self.signal.inside, *self.exits]) / 10, 1),
        ].astype("f")


def state(env, obs):
    queue, prior, key = dispatch(env, "Trend", {})
    allowed = key is not None and sum(env.vehicles) > 0
    return queue, prior, np.r_[obs, prior, float(allowed)].astype("f"), allowed


def load_policy(budget=300, seeds=SEEDS, variant="model"):
    arrays = []
    for seed in seeds:
        with np.load(ROOT / f"{variant}-{budget}-{seed}.npz") as f:
            arrays.append([f[k] for k in f.files])
    w, b, v, c = map(np.stack, zip(*arrays))

    def policy(x):
        if variant == "baseobs":
            x = x.copy()
            x[19:24] = 0
        values = (v @ np.maximum(w @ x + b, 0)[:, :, None]).squeeze(-1) + c
        return np.count_nonzero(values[:, 1] > values[:, 0]) > len(seeds) // 2

    return policy


def load_controller(name, seed):
    if name == "Residual300":
        return load_policy()
    if name == "TieDQN":
        folder = ROOT.parent / "ablation08" / f"both-{seed}"
        path = folder / "final.zip"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != json.loads((folder / "run.json").read_text())["sha256"]
        ):
            raise ValueError("Checkpoint mismatch")
        return DoubleDQN.load(path, device="cpu")


def choose(name, env, obs, model):
    queue, prior, x, allowed = state(env, obs)
    if name == "Residual300":
        return prior, prior ^ int(allowed and model(x)), allowed
    n, e, s, w = env.queues
    tie = n + s == e + w and all(env.action_masks())
    action = queue
    if tie:
        if name == "TieSwitch":
            action = 1 - queue
        if name == "TieDQN":
            action = decide("DoubleDQN", env, obs, model)[0]
        if name in ("Trend", "Arrival"):
            action = prior
            if name == "Arrival" and prior != queue:
                v = env.conn.vehicle
                for arm in ("EW", "NS")[queue]:
                    for uid in env.conn.edge.getLastStepVehicleIDs(arm + "_in"):
                        distance = env.conn.lane.getLength(
                            v.getLaneID(uid)
                        ) - v.getLanePosition(uid)
                        if v.getSpeed(uid) >= 0.1 and distance <= 5 * v.getSpeed(uid):
                            return queue, queue, tie
    return queue, action, tie
