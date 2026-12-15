"""Validated independent vehicle/pedestrian timelines and network-aware replay."""
import csv
import hashlib
import json
import math
from pathlib import Path

ARMS = "NESW"
CHANNELS = tuple(f"{kind}_{a}" for kind in ("veh", "ped") for a in ARMS)
STEP = 0.2
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def is_through(connection):
    # SUMO's geometric dir can label an offset turn as 's' at this skewed gate.
    return connection.get("to") == f"{OPPOSITE.get(connection.get('from')[0])}_out"


def tick(value):
    value = float(value)
    if not math.isfinite(value) or value < 0 or abs(value / STEP - round(value / STEP)) > 1e-7:
        raise ValueError("Times must be nonnegative finite multiples of 0.2 seconds")
    return round(value / STEP)


class SignalPlan:
    def __init__(self, document):
        self.document = document
        if document.get("schema_version") != 1 or document.get("basis") not in ("observed", "synthetic"):
            raise ValueError("Require a versioned observed/synthetic signal plan")
        if not document.get("source", "").strip():
            raise ValueError("Signal plan requires provenance")
        self.duration_ticks = tick(document["duration_s"])
        if self.duration_ticks == 0:
            raise ValueError("Signal duration must be positive")
        self.events = {}
        for event in document["events"]:
            channel, state = event["signal_id"], event["state"]
            if channel not in CHANNELS:
                raise ValueError(f"Unknown signal {channel}")
            allowed = {"red", "yellow", "green"} if channel.startswith("veh") else {
                "red", "green", "green_flashing", "red_flashing"}
            if state not in allowed:
                raise ValueError(f"Unsupported or unknown state {state} for {channel}")
            if "flashing" in state and document.get("flashing_policy") != "clearance_only":
                raise ValueError("Flashing needs an explicit clearance_only modeling policy")
            t = tick(event["elapsed_s"])
            if t >= self.duration_ticks:
                raise ValueError("Events must precede the finite observation end")
            self.events.setdefault(channel, []).append((t, state))
        if set(self.events) != set(CHANNELS):
            raise ValueError("All eight independently observed channels are required")
        for channel, events in self.events.items():
            events.sort()
            if events[0][0] != 0:
                raise ValueError(f"Missing initial state at t=0 for {channel}")
            if len({t for t, _ in events}) != len(events):
                raise ValueError(f"Duplicate event time for {channel}")
            if any(a[1] == b[1] for a, b in zip(events, events[1:])):
                raise ValueError(f"Repeated unchanged state for {channel}")
        self.change_ticks = sorted({t for events in self.events.values() for t, _ in events})
        # Circular vehicle signals cannot allow both conflicting road axes.
        for t in self.change_ticks:
            state = self.at_tick(t)
            moving = {a for a in ARMS if state[f"veh_{a}"] != "red"}
            if moving & set("EW") and moving & set("NS"):
                raise ValueError(f"Conflicting vehicle axes at {t * STEP:g} s")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.document, sort_keys=True).encode()).hexdigest()

    def at_tick(self, t):
        if not 0 <= t < self.duration_ticks:
            raise ValueError("Timeline exhausted; it is never silently repeated or extended")
        result = {}
        for channel, events in self.events.items():
            result[channel] = next(state for when, state in reversed(events) if when <= t)
        return result


class SignalLinks:
    """Translate circular signals to lane links; retain SUMO minor-turn yielding."""
    def __init__(self, net):
        self.last_served_axis = None
        self.links = net.findall("connection[@tl='gate']")
        self.size = max(int(c.get("linkIndex")) for c in self.links) + 1
        self.crossings = {e.get("id"): e.get("crossingEdges").split()[0][0]
                          for e in net.findall("edge[@function='crossing']")}
        self.crossing_by_arm = {a: edge for edge, a in self.crossings.items()}
        self.crossing_indices = {int(c.get("linkIndex")): self.crossings[c.get("to")]
                                 for c in self.links if c.get("to") in self.crossings}
        self.major_minor = {}
        phases = net.findall("tlLogic[@id='gate']/phase")
        for c in self.links:
            if c.get("from").endswith("_in"):
                i = int(c.get("linkIndex"))
                self.major_minor[i] = next(p.get("state")[i] for p in phases if p.get("state")[i] in "Gg")
        gate = net.find("junction[@id='gate']")
        internal = gate.get("intLanes").split()
        lane_connections = {}
        for c in net.findall("connection"):
            lane_connections.setdefault(f"{c.get('from')}_{c.get('fromLane')}", []).append(
                c.get("via") or f"{c.get('to')}_{c.get('toLane')}")

        def request_index(first):
            seen, pending = set(), [first]
            while pending:
                lane = pending.pop(0)
                if lane in internal:
                    return internal.index(lane)
                if lane not in seen:
                    seen.add(lane)
                    pending.extend(lane_connections.get(lane, []))
            raise ValueError(f"Cannot resolve internal conflict index for {first}")

        self.foe_crossings = {}
        self.internal_foe_crossings = {}
        for c in net.findall("connection"):
            if not c.get("from").endswith("_in"):
                continue
            if not c.get("via"):
                continue  # sidewalk connection
            request = gate.find(f"request[@index='{request_index(c.get('via'))}']")
            foes = request.get("foes")[::-1]
            crossing_foes = {a for edge, a in self.crossings.items()
                              if foes[internal.index(edge + "_0")] == "1"}
            if c.get("tl") == "gate":
                self.foe_crossings[int(c.get("linkIndex"))] = crossing_foes
            pending, seen = [c.get("via")], set()
            while pending:
                lane = pending.pop()
                if lane in seen or not lane.startswith(":"):
                    continue
                seen.add(lane)
                self.internal_foe_crossings[lane] = crossing_foes
                pending.extend(lane_connections.get(lane, []))

    def compile(self, channels, *, strict=True):
        state = ["r"] * self.size
        walking = {a for a in ARMS if channels[f"ped_{a}"] == "green"} | {"P"}
        for c in self.links:
            i = int(c.get("linkIndex"))
            src = c.get("from")
            if src.endswith("_in"):
                color = channels[f"veh_{src[0]}"]
                state[i] = {"red": "r", "yellow": "y", "green": self.major_minor[i]}[color]
                conflicts = self.foe_crossings[i] & walking
                if color == "green" and conflicts:
                    if is_through(c) and strict:
                        raise ValueError(f"Vehicle through movement conflicts with pedestrian green: {src}")
                    state[i] = "g"
            elif i in self.crossing_indices:
                state[i] = "G" if self.crossing_indices[i] in walking else "r"
        return "".join(state)

    def protect(self, requested, occupied_arms, occupied_internal=(), previous_actual=None):
        """Hold a whole circular approach red when its through path is occupied."""
        held = {c.get("from")[0] for c in self.links
                if c.get("from").endswith("_in") and is_through(c)
                and requested[int(c.get("linkIndex"))] in "Gg"
                and self.foe_crossings[int(c.get("linkIndex"))] & occupied_arms}
        actual = list(requested)
        for c in self.links:
            if c.get("from").endswith("_in") and c.get("from")[0] in held:
                actual[int(c.get("linkIndex"))] = "r"
        held_signals = [f"veh_{a}" for a in sorted(held)]
        # Delay a new WALK admission if a previously committed vehicle is still
        # sweeping that crossing. Existing walkers continue to clear normally.
        if previous_actual is not None:
            active = {c.get("from")[0] for c in self.links if c.get("from").endswith("_in")
                      and requested[int(c.get("linkIndex"))] in "Gg"}
            axis = ("EW" if active & set("EW") else "NS") if active else None
            if axis and self.last_served_axis not in (None, axis) and occupied_internal:
                for c in self.links:
                    if c.get("from").endswith("_in") and c.get("from")[0] in active:
                        actual[int(c.get("linkIndex"))] = "r"
                held_signals.extend(f"veh_{a}" for a in sorted(active))
            vehicle_foes = set().union(*(self.internal_foe_crossings.get(lane, set()) for lane in occupied_internal))
            for i, arm in self.crossing_indices.items():
                if requested[i] in "Gg" and previous_actual[i] not in "Gg" and arm in vehicle_foes:
                    actual[i] = "r"
                    held_signals.append(f"ped_{arm}")
            delivered = {c.get("from")[0] for c in self.links if c.get("from").endswith("_in")
                         and actual[int(c.get("linkIndex"))] in "Gg"}
            if delivered:
                self.last_served_axis = "EW" if delivered & set("EW") else "NS"
        return "".join(actual), sorted(set(held_signals))

    def channels_from_state(self, state):
        channels = {}
        for a in ARMS:
            values = [state[int(c.get("linkIndex"))] for c in self.links if c.get("from") == f"{a}_in"]
            channels[f"veh_{a}"] = "green" if any(v in "Gg" for v in values) else "yellow" if "y" in values else "red"
            values = [state[i] for i, arm in self.crossing_indices.items() if arm == a]
            channels[f"ped_{a}"] = "green" if any(v in "Gg" for v in values) else "red"
        return channels


class ReplaySignal:
    def __init__(self, plan, links):
        self.plan, self.links = plan, links
        # Compile all event boundaries before starting SUMO, rejecting conflicts.
        self.compiled = {t: links.compile(plan.at_tick(t)) for t in plan.change_ticks}

    def requested(self, t):
        self.plan.at_tick(t)  # enforce finite horizon
        return self.compiled[next(when for when in reversed(self.plan.change_ticks) if when <= t)]


class SafetyTransitions:
    """Give actual green displays a yellow/red clearance before an interlock stop.

    Nominal pedestrian events can interrupt a vehicle green between policy
    decisions. A direct green-to-red override is unsafe for approaching traffic.
    These engineering minimums apply to every research controller, including
    replay; deviations from its nominal timeline remain visible in the trace.
    """
    def __init__(self, links, yellow_s=3, red_s=2):
        self.links = links
        self.yellow_ticks, self.red_ticks = tick(yellow_s), tick(red_s)
        self.remaining = {a: [0, 0] for a in ARMS}
        self.indices = {a: [int(c.get("linkIndex")) for c in links.links if c.get("from") == f"{a}_in"] for a in ARMS}
        self.last_axis = None

    def apply(self, desired, previous, occupied_internal=()):
        actual, closing = list(desired), set()
        prior_active = {a for a, indices in self.indices.items() if any(previous[i] in "Gg" for i in indices)}
        if self.last_axis is None and prior_active:
            self.last_axis = "EW" if prior_active & set("EW") else "NS"
        for arm, indices in self.indices.items():
            yellow, red = self.remaining[arm]
            was_green = any(previous[i] in "Gg" for i in indices)
            wants_green = any(desired[i] in "Gg" for i in indices)
            if not yellow and not red and was_green and not wants_green:
                yellow, red = self.yellow_ticks, self.red_ticks
            if yellow:
                closing.add(arm)
                for i in indices:
                    actual[i] = "y"
                yellow -= 1
            elif red:
                closing.add(arm)
                # A minimum must never truncate a longer measured yellow.
                # Start all-red only after both the minimum and nominal
                # yellow have ended.
                extending_yellow = any(previous[i] == "y" for i in indices) and any(desired[i] == "y" for i in indices)
                for i in indices:
                    actual[i] = "y" if extending_yellow else "r"
                if not extending_yellow:
                    red -= 1
            elif not was_green and any(desired[i] == "y" for i in indices):
                # The approach was already stopped by an interlock. Do not
                # redisplay the tail of a nominal yellow after a completed red.
                for i in indices:
                    actual[i] = "r"
            self.remaining[arm] = [yellow, red]
        active = {a for a, indices in self.indices.items() if any(actual[i] in "Gg" for i in indices)}
        for axis, other in (("EW", "NS"), ("NS", "EW")):
            entrants = active & set(axis)
            other_moving = any(actual[i] in "Ggy" for a in other for i in self.indices[a])
            if entrants and (other_moving or closing & set(other) or
                             (self.last_axis not in (None, axis) and occupied_internal)):
                for arm in entrants:
                    for i in self.indices[arm]:
                        actual[i] = "r"
        # A new WALK must wait for conflicting through approaches to finish
        # yellow and all-red. Permissive turns continue to yield in SUMO.
        for i, arm in self.links.crossing_indices.items():
            if actual[i] not in "Gg" or previous[i] in "Gg" or arm not in ARMS:
                continue
            for c in self.links.links:
                if c.get("from").endswith("_in") and is_through(c):
                    index = int(c.get("linkIndex"))
                    if arm in self.links.foe_crossings[index] and (
                            actual[index] in "Ggy" or c.get("from")[0] in closing):
                        actual[i] = "r"
                        break
        delivered = {a for a, indices in self.indices.items() if any(actual[i] in "Gg" for i in indices)}
        if delivered:
            self.last_axis = "EW" if delivered & set("EW") else "NS"
        held = {f"veh_{a}" for a, indices in self.indices.items() if any(actual[i] != desired[i] for i in indices)}
        held.update(f"ped_{a}" for i, a in self.links.crossing_indices.items() if actual[i] != desired[i])
        return "".join(actual), sorted(held)


def open_trace(path):
    stream = Path(path).open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(stream, fieldnames=["time_s", *CHANNELS, "requested_tls", "actual_tls", "held_signals"])
    writer.writeheader()
    return stream, writer
