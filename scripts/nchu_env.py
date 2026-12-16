"""Single-agent Gymnasium environment for the NCHU main gate."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree as ET

import gymnasium as gym
import numpy as np
import traci
import traci.constants as tc

from nchu_demand import ARMS, load_counts, load_directions, routes
from nchu_scenario import network
from nchu_parking import apply_parking_gate
from nchu_simulation_options import WALKINGAREA_DETAIL, pedestrian_options
from nchu_signal_plan import SignalPlan, SignalLinks, ReplaySignal, SafetyTransitions, STEP, open_trace, tick
from nchu_research_metrics import ResearchMetrics, COMPONENTS, PROFILES, reward_from_components


class Signal:
    """Two compatible green groups, each with protected transition stages."""

    def __init__(self, net):
        tls = net.find("tlLogic[@id='gate']")
        phases = tls.findall("phase")
        self.states = [p.get("state") for p in phases]
        self.durations = [int(p.get("duration")) for p in phases]
        self.crossings = [e.get("id") for e in net.findall("edge[@function='crossing']")]
        links = net.findall("connection[@tl='gate']")
        if self.durations != [20, 5, 3, 2] * 2 or len(self.crossings) != 5:
            raise ValueError("Unrecognized NCHU clearance program")
        # Group 0/1 are defined by the generated program; verify the incoming arms.
        self.arms = []
        for base in (0, 4):
            green, clear, yellow, red = self.states[base:base + 4]
            active = set()
            for link in links:
                i = int(link.get("linkIndex"))
                src = link.get("from")
                if src.endswith("_in"):
                    if green[i] in "Gg":
                        active.add(src[0])
                    valid = clear[i] == green[i] and yellow[i] == ("y" if green[i] in "gG" else "r")
                else:
                    valid = clear[i] == yellow[i] == "r"
                if not valid or red[i] != "r":
                    raise ValueError("Invalid green-to-red clearance sequence")
            self.arms.append(active)
        if self.arms != [set("EW"), set("NS")]:
            raise ValueError("Unexpected action-to-arm mapping")
        self.phase = 0
        self.elapsed = 0

    def advance(self, action, occupied):
        """Choose the display for the upcoming second; elapsed counts prior full seconds."""
        stage = self.phase % 4
        if stage == 0:
            change = self.elapsed >= 45 or (action != self.phase // 4 and self.elapsed >= 10)
        else:
            change = self.elapsed >= self.durations[self.phase] and (stage != 3 or not occupied)
        if change:
            self.phase = (self.phase + 1) % 8
            self.elapsed = 0
        self.elapsed += 1
        return change


class GateEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, counts, *, reward_profile="legacy_main_queue", observation_version=None,
                 signal_plan=None, pedestrian_plan=None, pedestrian_directions=None, record_trace=False,
                 horizon_s=None, layout=None):
        super().__init__()
        self.counts = Path(counts)
        self.layout = layout
        self.bins = load_counts(self.counts)
        with self.counts.open(encoding="utf-8-sig", newline="") as stream:
            provenance = next(csv.DictReader(stream))
        self.demand_basis, self.demand_source = provenance["basis"], provenance["source"]
        if reward_profile not in PROFILES:
            raise ValueError("Only legacy_main_queue and balanced_wait are implemented")
        self.reward_profile = reward_profile
        self.observation_version = observation_version or ("legacy_v1" if reward_profile == "legacy_main_queue" else "research_v1")
        if self.observation_version not in ("legacy_v1", "research_v1"):
            raise ValueError("Unknown observation version")
        self.plan = SignalPlan.load(signal_plan) if signal_plan else None
        self.pedestrian_plan = SignalPlan.load(pedestrian_plan) if pedestrian_plan else None
        if self.plan and self.pedestrian_plan:
            raise ValueError("Full replay already includes pedestrians; supply only one timeline")
        self.service_plan = self.plan or self.pedestrian_plan
        if self.service_plan and self.observation_version == "legacy_v1":
            raise ValueError("Independent replay requires research_v1 observations; legacy phase indices are not meaningful")
        self.directions = load_directions(pedestrian_directions, self.bins)
        self.record_trace = record_trace
        self.horizon = 900 * len(self.bins) + 900
        if self.service_plan:
            self.horizon = self.service_plan.duration_ticks * STEP
        if horizon_s is not None:
            horizon_s = tick(horizon_s) * STEP
            if self.service_plan and horizon_s != self.horizon:
                raise ValueError("Timeline and explicit episode duration must match")
            self.horizon = horizon_s
        if self.horizon < 900 * len(self.bins):
            raise ValueError("Episode does not cover all demand injection bins")
        self.action_space = gym.spaces.Discrete(2)
        size = 19 if self.observation_version == "legacy_v1" else len(ResearchMetrics.observation_names())
        self.observation_space = gym.spaces.Box(0, 1, (size,), dtype=np.float32)
        self.tmp = None
        self.conn = None
        self.trace_stream = self.cost_stream = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.traffic_seed = int(seed if seed is not None else self.np_random.integers(0, 2**31 - 1))
        self.tmp = TemporaryDirectory(prefix="nchu-env-")
        self.directory = Path(self.tmp.name)
        try:
            network(self.directory, self.layout)
            net_file = self.directory / "gate.net.xml"
            route_file = self.directory / "gate.rou.xml"
            self.signal = Signal(ET.parse(net_file))
            self.links = SignalLinks(ET.parse(net_file))
            self.replay = ReplaySignal(self.plan, self.links) if self.plan else None
            routes(self.bins, self.traffic_seed, route_file, net_file, self.directions)
            self.research = ResearchMetrics(ET.parse(net_file), ET.parse(route_file))
            self.route_hash = hashlib.sha256(route_file.read_bytes()).hexdigest()
            label = uuid4().hex
            command = ["sumo", "-n", str(net_file), "-r", str(route_file), "--seed", str(self.traffic_seed),
                         "--tripinfo-output", str(self.directory / "trips.xml"),
                         "--statistic-output", str(self.directory / "stats.xml"),
                         "--collision.action", "warn", "--collision.check-junctions", "true",
                         "--step-length", "0.2", "--no-step-log", "true"]
            command += ["--error-log", str(self.directory / "sumo.log")]
            command += pedestrian_options()
            if self.record_trace:
                command += ["--fcd-output", str(self.directory / "trace.xml.gz")]
            traci.start(command, label=label)
            self.conn = traci.getConnection(label)
            self.requested_state = self.replay.requested(0) if self.replay else self.signal.states[0]
            if self.pedestrian_plan:
                initial = self.links.channels_from_state(self.requested_state)
                initial.update({key: value for key, value in self.pedestrian_plan.at_tick(0).items() if key.startswith("ped_")})
                self.requested_state = self.links.compile(initial, strict=False)
            self.actual_state = self.requested_state
            if self.pedestrian_plan:
                self.actual_state, _ = self.links.protect(self.requested_state,
                    {a for a in ARMS if initial[f"ped_{a}"] == "green"})
            self.actual_channels = self.plan.at_tick(0) if self.plan else self.links.channels_from_state(self.actual_state)
            self.safe_transitions = SafetyTransitions(self.links)
            self.nominal_channels = self.actual_channels.copy()
            self.phase_change_time = 0.0
            self.conn.trafficlight.setRedYellowGreenState("gate", self.actual_state)
            if self.record_trace:
                self.trace_stream, self.trace_writer = open_trace(self.directory / "signal_trace.csv")
                self.cost_stream = (self.directory / "cost_trace.csv").open("w", encoding="utf-8", newline="")
                self.cost_writer = csv.DictWriter(self.cost_stream, fieldnames=["time_s", *COMPONENTS, "reward", "episode_reward"])
                self.cost_writer.writeheader()
            for arm in ARMS:
                self.conn.edge.subscribe(arm + "_in", [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
            for crossing in self.signal.crossings:
                self.conn.edge.subscribe(crossing, [tc.LAST_STEP_PERSON_ID_LIST])
        except BaseException:
            self.close()
            raise
        self.pedestrian_wait = Counter()
        self.time = self.queue_sum = self.queue_peak = 0
        self.reward_total = self.last_queue_sample_time = 0.0
        self.occupied = False
        self.queues = [0] * 4
        self.vehicles = [0] * 4
        return self.observation(), {"traffic_seed": self.traffic_seed, "route_sha256": self.route_hash,
                                    "demand_basis": self.demand_basis, "demand_source": self.demand_source,
                                    "observation_version": self.observation_version, "reward_profile": self.reward_profile,
                                    "observation_names": ResearchMetrics.observation_names() if self.observation_version == "research_v1" else None,
                                    "signal_plan_sha256": self.plan.sha256 if self.plan else None,
                                    "pedestrian_plan_sha256": self.service_plan.sha256 if self.service_plan else None}

    def observation(self):
        if self.observation_version == "research_v1":
            return self.research.observation(self.actual_channels, self.time - self.phase_change_time,
                                             self.horizon, self.reward_profile)
        values = [min(x / 40, 1) for x in self.queues + self.vehicles]
        values.extend(int(i == self.signal.phase) for i in range(8))
        values.extend((min(self.signal.elapsed / 45, 1), self.time / self.horizon, float(self.occupied)))
        return np.asarray(values, dtype=np.float32)

    def step(self, action):
        if self.conn is None:
            raise RuntimeError("Call reset() before stepping")
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0 (EW) or 1 (NS)")
        before = self.research.costs.copy()
        for decision_tick in range(25):
            if self.replay:
                channels = self.plan.at_tick(round(self.time / STEP))
                requested = self.replay.requested(round(self.time / STEP))
            else:
                if decision_tick % 5 == 0:
                    self.signal.advance(action, self.occupied)
                requested = self.signal.states[self.signal.phase]
                channels = self.links.channels_from_state(requested)
                if self.pedestrian_plan:
                    channels.update({key: value for key, value in self.pedestrian_plan.at_tick(round(self.time / STEP)).items()
                                     if key.startswith("ped_")})
                    requested = self.links.compile(channels, strict=False)
            if channels != self.nominal_channels:
                self.phase_change_time = self.time
                self.nominal_channels = channels.copy()
            protected_walks = self.research.occupied_arms | ({a for a in ARMS if channels[f"ped_{a}"] == "green"}
                                                          if self.pedestrian_plan else set())
            actual, held = self.links.protect(requested, protected_walks,
                                             self.research.occupied_vehicle_lanes, self.actual_state)
            actual, transition_holds = self.safe_transitions.apply(actual, self.actual_state,
                self.research.occupied_vehicle_lanes)
            held = sorted(set(held) | set(transition_holds))
            self.requested_state = requested
            if actual != self.actual_state:
                self.conn.trafficlight.setRedYellowGreenState("gate", actual)
            self.actual_state = actual
            self.actual_channels = self.links.channels_from_state(actual)
            for a in ARMS:
                if "flashing" in channels[f"ped_{a}"]:
                    self.actual_channels[f"ped_{a}"] = channels[f"ped_{a}"]
            if held:
                self.research.intervention_steps += 1
            if self.record_trace:
                self.trace_writer.writerow({"time_s": f"{self.time:.1f}", **channels,
                                            "requested_tls": requested, "actual_tls": actual,
                                            "held_signals": " ".join(held)})
            apply_parking_gate(self.conn)
            self.conn.simulationStep()
            for person in self.conn.simulation.getDepartedPersonIDList():
                self.conn.person.subscribe(person, [tc.VAR_SPEED])
            for person, values in self.conn.person.getAllSubscriptionResults().items():
                if 0 <= values[tc.VAR_SPEED] < 0.1:
                    self.pedestrian_wait[person] += STEP
            self.research.sample(self.conn, self.actual_channels)
            self.time = round(self.conn.simulation.getTime(), 6)
            self.queues = [self.research.snapshot[a]["queue"] for a in ARMS]
            self.vehicles = [self.research.snapshot[a]["vehicles"] for a in ARMS]
            self.occupied = bool(self.research.occupied_arms)
            if round(self.time / STEP) % 5 == 0 or self.time >= self.horizon:
                queue = sum(self.queues)
                self.queue_peak = max(queue, self.queue_peak)
                increment = queue * (self.time - self.last_queue_sample_time)
                self.queue_sum += increment
                self.research.costs["legacy_queue_s"] += increment
                self.last_queue_sample_time = self.time
            if self.time >= self.horizon:
                break
        costs = {k: self.research.costs[k] - before[k] for k in COMPONENTS}
        reward = reward_from_components(self.reward_profile, costs)
        self.reward_total += reward
        if self.record_trace:
            self.cost_writer.writerow({"time_s": self.time, **costs, "reward": reward, "episode_reward": self.reward_total})
        done = self.time >= self.horizon
        info = {"step_reward_components": costs, "action_ignored_for_replay": bool(self.replay)}
        if done:
            self.conn.close()
            self.conn = None
            info.update(self.metrics())
            for stream in (self.trace_stream, self.cost_stream):
                if stream:
                    stream.flush()
        return self.observation(), float(reward), False, done, info

    def metrics(self):
        trips = ET.parse(self.directory / "trips.xml")
        stats = ET.parse(self.directory / "stats.xml")
        vehicles = trips.findall("tripinfo")
        walks = trips.findall("personinfo/walk")
        counts = Counter()
        for bucket in self.bins.values():
            for (_, _, mode), count in bucket.items():
                counts[mode] += count

        def mean(elements, attribute):
            return sum(float(e.get(attribute)) for e in elements) / len(elements) if elements else None

        return {"traffic_seed": self.traffic_seed, "route_sha256": self.route_hash,
                "seconds": self.time, "vehicle_arrivals": len(vehicles), "pedestrian_arrivals": len(walks),
                "unfinished_vehicles": counts["car"] + counts["motorcycle"] - len(vehicles),
                "unfinished_pedestrians": counts["pedestrian"] - len(walks),
                "mean_vehicle_wait_s": mean(vehicles, "waitingTime"), "mean_vehicle_trip_s": mean(vehicles, "duration"),
                "mean_pedestrian_wait_s": (sum(self.pedestrian_wait[p.get("id")] for p in trips.findall("personinfo"))
                                           / len(walks) if walks else None), "mean_total_queue": self.queue_sum / self.time,
                "max_total_queue": self.queue_peak, "episode_reward": self.reward_total,
                "legacy_queue_return": -self.queue_sum,
                "reward_profile": self.reward_profile, "observation_version": self.observation_version,
                "pedestrian_walkingarea_detail": WALKINGAREA_DETAIL,
                "controller": "replay" if self.replay else "decision_requests",
                "signal_plan_sha256": self.plan.sha256 if self.plan else None,
                "pedestrian_plan_sha256": self.service_plan.sha256 if self.service_plan else None,
                "pedestrian_program_basis": self.service_plan.document["basis"] if self.service_plan else "synthetic_assumption",
                "signal_basis": self.plan.document["basis"] if self.plan else "synthetic_assumption",
                "demand_basis": self.demand_basis, "demand_source": self.demand_source,
                "replay_label": ("timing_with_safety_adjustment" if self.research.intervention_steps else "nominal_timing") if self.plan else None,
                **self.research.summary(),
                "jammed_pedestrians": (self.directory/'sumo.log').read_text(encoding='utf-8',errors='replace').count('is jammed'),
                "collisions": int(stats.find("safety").get("collisions")),
                "emergency_braking": int(stats.find("safety").get("emergencyBraking", "0")),
                "emergency_stops": int(stats.find("safety").get("emergencyStops", "0")),
                "vehicle_teleports": int(stats.find("teleports").get("total")),
                "pedestrian_teleports": int(stats.find("personTeleports").get("total")) if stats.find("personTeleports") is not None else None}

    def close(self):
        for name in ("trace_stream", "cost_stream"):
            stream = getattr(self, name, None)
            if stream:
                stream.close()
                setattr(self, name, None)
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None
