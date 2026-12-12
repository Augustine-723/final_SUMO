"""Optional extensions for local experiments. Original Phase 6 inputs stay unchanged."""

import gymnasium as gym
import numpy as np
import traci.constants as tc
from nchu_demand import ARMS
from nchu_env import GateEnv, Signal


class WalkSignal(Signal):
    """Exclusive pedestrian window between vehicle groups. Simulation use only."""

    def __init__(self, net):
        super().__init__(net)
        crossing_ids = set(self.crossings)
        ped = {
            int(c.get("linkIndex"))
            for c in net.findall("connection[@tl='gate']")
            if c.get("to") in crossing_ids
        }
        if len(ped) != 4:
            raise ValueError("Expected four signal-controlled crossings")
        self.walk_state = "".join(
            "G" if i in ped else "r" for i in range(len(self.states[0]))
        )
        self.states = [
            "".join("r" if i in ped else light for i, light in enumerate(state))
            for state in self.states
        ]
        self.walk = 0

    def advance(self, action, occupied):
        # Hold the existing all-red phase index so the two-action ABI is stable.
        if self.phase % 4 == 3 and self.elapsed >= self.durations[self.phase]:
            if self.walk < 10:
                self.walk += 1
                return self.walk == 1
            if self.walk < 15 or occupied:
                self.walk += 1
                return self.walk == 11
            self.walk = 0
        return super().advance(action, occupied)

    @property
    def display(self):
        return self.walk_state if 1 <= self.walk <= 10 else self.states[self.phase]


class StudyEnv(GateEnv):
    def __init__(
        self, counts, geometry=None, *, extended=False, exclusive=False, balanced=False
    ):
        super().__init__(counts, geometry)
        self.extended = extended
        self.balanced = balanced
        self.signal_type = WalkSignal if exclusive else Signal
        if extended:
            self.observation_space = gym.spaces.Box(0, 1, (28,), dtype=np.float32)

    def reset(self, **kwargs):
        self.changed = 0
        self.long_seconds = 0
        self.wait_streak = {}
        self.downstream = [0] * 4
        self.walkers = 0
        return super().reset(**kwargs)

    def after_second(self, edges):
        if self.extended or self.balanced:
            self.walkers = sum(
                0 <= v[tc.VAR_SPEED] < 0.1
                for v in self.conn.person.getAllSubscriptionResults().values()
            )
        if self.extended:
            self.downstream = [
                edges[a + "_out"][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for a in ARMS
            ]
        if self.balanced:
            remaining = {}
            for a in ARMS:
                for uid in edges[a + "_in"][tc.LAST_STEP_VEHICLE_ID_LIST]:
                    if self.conn.vehicle.getSpeed(uid) < 0.1:
                        remaining[uid] = self.wait_streak.get(uid, 0) + 1
            self.long_seconds += sum(v > 30 for v in remaining.values())
            self.wait_streak = remaining

    def observation(self):
        base = super().observation()
        if not self.extended:
            return base
        n, e, s, w = self.queues
        extra = [
            (e + w - n - s) / max(1, sum(self.queues)) / 2 + 0.5,
            min(self.walkers / 40, 1),
            *map(float, self.action_masks()),
            min(getattr(self.signal, "walk", 0) / 15, 1),
        ]
        extra.extend(min(x / 40, 1) for x in self.downstream)
        return np.concatenate((base, np.array(extra, dtype=np.float32)))

    def step(self, action):
        old = sum(self.pedestrian_wait.values())
        phase = self.signal.phase
        delayed = self.long_seconds
        obs, reward, term, trunc, info = super().step(action)
        if self.balanced:
            switched = phase % 4 == 0 and phase != self.signal.phase
            reward -= 0.5 * (sum(self.pedestrian_wait.values()) - old)
            reward -= 0.5 * (self.long_seconds - delayed) + 0.1 * switched
        return obs, reward, term, trunc, info
