"""0.2-second auditable waiting costs and versioned research observations."""
from collections import Counter
import numpy as np

ARMS = "NESWP"
PROFILES = ("legacy_main_queue", "balanced_wait")
COMPONENTS = ("legacy_queue_s", "vehicle_stopped_s", "departure_delay_s", "pedestrian_wait_s", "actual_switches")


def reward_from_components(profile, costs):
    if profile == "legacy_main_queue":
        return -costs["legacy_queue_s"]
    if profile == "balanced_wait":
        return -(costs["vehicle_stopped_s"] + costs["departure_delay_s"] + costs["pedestrian_wait_s"])
    raise ValueError(f"Unsupported reward profile {profile}; fair/adaptive profiles remain proposals")


class ResearchMetrics:
    def __init__(self, net, traffic):
        self.origin = {v.get("id"): v.find("route").get("edges")[0][0] for v in traffic.findall("vehicle")}
        self.modes = {v.get("id"): v.get("type") for v in traffic.findall("vehicle")}
        self.scheduled = sorted((float(v.get("depart")), v.get("id")) for v in traffic.findall("vehicle"))
        self.person_arm = {p.get("id"): p.find("walk").get("edges")[0][0] for p in traffic.findall("person")}
        self.crossings = {e.get("id"): e.get("crossingEdges").split()[0][0]
                          for e in net.findall("edge[@function='crossing']")}
        self.capacity = {}
        for a in ARMS:
            lanes = net.findall(f"edge[@id='{a}_in']/lane")
            self.capacity[a] = max(1.0, sum(float(l.get("length")) / (7.5 if "passenger" in l.get("allow", "") else 3.5)
                                            for l in lanes if "motorcycle" in l.get("allow", "")))
        self.costs = Counter({k: 0.0 for k in COMPONENTS})
        self.vehicle_wait, self.pending_wait, self.person_wait = Counter(), Counter(), Counter()
        self.wait_by_origin, self.wait_by_mode = Counter(), Counter()
        self.inserted, self.crossed = set(), set()
        self.seen_people = set()
        self.due, self.due_index = set(), 0
        self.last_green = {a: 0.0 for a in ARMS}
        self.max_queue = Counter()
        self.queue_area = Counter()
        self.occupied_arms = set()
        self.occupied_vehicle_lanes = set()
        self.snapshot = {a: {"queue": 0, "vehicles": 0, "max_wait_s": 0.0, "pending": 0} for a in ARMS}
        self.ped_snapshot = {a: {"waiting": 0, "max_wait_s": 0.0, "occupied": False} for a in "NESW"}
        self.previous_active = None
        self.previous_parking_ids = set()
        self.intervention_steps = 0
        self.now = 0.0

    def sample(self, conn, channels, dt=0.2):
        before = self.costs.copy()
        self.now = conn.simulation.getTime()
        self.inserted.update(conn.simulation.getDepartedIDList())
        while self.due_index < len(self.scheduled) and self.scheduled[self.due_index][0] < self.now - 1e-8:
            self.due.add(self.scheduled[self.due_index][1])
            self.due_index += 1
        pending = self.due - self.inserted
        self.costs["departure_delay_s"] += dt * len(pending)
        for vehicle in pending:
            self.pending_wait[vehicle] += dt
            self.wait_by_origin[self.origin[vehicle]] += dt
            self.wait_by_mode[self.modes[vehicle]] += dt
        live = conn.vehicle.getIDList()
        self.occupied_vehicle_lanes = set()
        for vehicle in live:
            if conn.vehicle.getRoadID(vehicle).startswith(":"):
                self.occupied_vehicle_lanes.add(conn.vehicle.getLaneID(vehicle))
            if conn.vehicle.getSpeed(vehicle) < 0.1:
                self.vehicle_wait[vehicle] += dt
                self.costs["vehicle_stopped_s"] += dt
                self.wait_by_origin[self.origin[vehicle]] += dt
                self.wait_by_mode[self.modes[vehicle]] += dt
        for a in ARMS:
            ids = conn.edge.getLastStepVehicleIDs(f"{a}_in")
            queue = conn.edge.getLastStepHaltingNumber(f"{a}_in")
            self.snapshot[a] = {"queue": queue, "vehicles": len(ids),
                                "max_wait_s": max((self.vehicle_wait[v] for v in ids), default=0.0),
                                "pending": sum(self.origin[v] == a for v in pending)}
            self.max_queue[a] = max(self.max_queue[a], queue)
            self.queue_area[a] += dt * queue
        self.ped_snapshot = {a: {"waiting": 0, "max_wait_s": 0.0, "occupied": False} for a in "NESW"}
        self.occupied_arms = set()
        for person in conn.person.getIDList():
            self.seen_people.add(person)
            road = conn.person.getRoadID(person)
            if road in self.crossings:
                self.crossed.add(person)
                arm = self.crossings[road]
                self.occupied_arms.add(arm)
                if arm in self.ped_snapshot:
                    self.ped_snapshot[arm]["occupied"] = True
            if person not in self.crossed and conn.person.getSpeed(person) < 0.1:
                arm = self.person_arm[person]
                self.person_wait[person] += dt
                self.costs["pedestrian_wait_s"] += dt
                self.ped_snapshot[arm]["waiting"] += 1
                self.ped_snapshot[arm]["max_wait_s"] = max(self.ped_snapshot[arm]["max_wait_s"], self.person_wait[person])
        active = frozenset(a for a in "NESW" if channels[f"veh_{a}"] == "green")
        if active:
            if self.previous_active is not None and active != self.previous_active:
                self.costs["actual_switches"] += 1
            self.previous_active = active
        for a in "NESW":
            if a in active:
                self.last_green[a] = self.now
        parking_ids = set(conn.edge.getLastStepVehicleIDs("P_in"))
        # No parking signal exists: measure time since an actual exit admission.
        if any(v in live and conn.vehicle.getRoadID(v).startswith(":") for v in self.previous_parking_ids - parking_ids):
            self.last_green["P"] = self.now
        self.previous_parking_ids = parking_ids
        return {k: self.costs[k] - before[k] for k in COMPONENTS}

    @staticmethod
    def observation_names():
        return ([f"{a}_{field}" for a in ARMS for field in ("queue", "vehicles", "max_wait", "service_age", "pending")]
                + [f"ped_{a}_{field}" for a in "NESW" for field in ("waiting", "max_wait", "occupied")]
                + [f"veh_{a}_{color}" for a in "NESW" for color in ("red", "yellow", "green")]
                + [f"ped_{a}_{color}" for a in "NESW" for color in ("red", "clearance", "green")]
                + ["nominal_stage_elapsed", "episode_elapsed", "vehicle_reward_weight", "pedestrian_reward_weight"])

    def observation(self, channels, elapsed, horizon, profile):
        values = []
        for a in ARMS:
            s = self.snapshot[a]
            values.extend((s["queue"] / self.capacity[a], s["vehicles"] / self.capacity[a],
                           s["max_wait_s"] / 120, (self.now - self.last_green[a]) / 120,
                           s["pending"] / self.capacity[a]))
        for a in "NESW":
            p = self.ped_snapshot[a]
            values.extend((p["waiting"] / 20, p["max_wait_s"] / 120, float(p["occupied"])))
        for a in "NESW":
            values.extend(float(channels[f"veh_{a}"] == color) for color in ("red", "yellow", "green"))
        for a in "NESW":
            state = channels[f"ped_{a}"]
            values.extend((float(state == "red"), float("flashing" in state), float(state == "green")))
        values.extend((elapsed / 120, self.now / horizon, 1.0, float(profile == "balanced_wait")))
        return np.clip(np.asarray(values, dtype=np.float32), 0, 1)

    def summary(self):
        def stats(values):
            values = list(values)
            return {"mean_s": float(np.mean(values)) if values else None,
                    "p95_s": float(np.percentile(values, 95)) if values else None,
                    "max_s": max(values) if values else None}
        effective = {v: self.vehicle_wait[v] + self.pending_wait[v] for v in self.due}
        people = {p: self.person_wait[p] for p in self.seen_people}
        return {"reward_components": dict(self.costs),
                "effective_vehicle_wait": stats(effective.values()),
                "roadside_pedestrian_wait": stats(people.values()),
                "roadside_pedestrian_wait_by_crossing": {a: stats(w for p, w in people.items() if self.person_arm[p] == a)
                                                        for a in "NESW"},
                "pedestrian_wait_coverage": {"scheduled": len(self.person_arm), "seen": len(self.seen_people)},
                "effective_vehicle_wait_by_origin": {a: stats(w for v, w in effective.items() if self.origin[v] == a) for a in ARMS},
                "effective_vehicle_wait_by_mode": {m: stats(w for v, w in effective.items() if self.modes[v] == m) for m in ("car", "motorcycle")},
                "max_queue_by_arm": {a: self.max_queue[a] for a in ARMS},
                "mean_queue_by_arm": {a: self.queue_area[a] / self.now if self.now else 0.0 for a in ARMS},
                "mean_network_stopped_vehicles": self.costs["vehicle_stopped_s"] / self.now if self.now else 0.0,
                "safety_intervention_steps": self.intervention_steps,
                "safety_intervention_s": self.intervention_steps * 0.2,
                "queue_reference": self.capacity,
                "normalizer_note": "Storage proxies: 7.5 m/passenger lane, 3.5 m/motorcycle-only lane; wait/age 120 s; pedestrian queue 20. Not observed capacities."}
