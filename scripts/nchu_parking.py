"""Behavioral reference-light gate for the unsignalized motorcycle exit.

Only speed is restricted; SUMO's normal junction and pedestrian yielding remains
enabled. No additional traffic light or random violation model is introduced.
"""
import json
import os
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree as ET

import traci
from nchu_simulation_options import pedestrian_options


def reference_green(conn, destination):
    reference = "W_in" if destination == "E_out" else "N_in"
    state = conn.trafficlight.getRedYellowGreenState("gate")
    return any(state[i] in "gG" and any(link[0].startswith(reference + "_") for link in links)
               for i, links in enumerate(conn.trafficlight.getControlledLinks("gate")))


def apply_parking_gate(conn):
    """Brake to a buffer before the minor junction when the reference is red.

    Apply before every simulation step. Vehicles already inside the junction finish
    crossing normally; a green reference never overrides a foe or pedestrian.
    """
    held = 0
    vehicles = set(conn.edge.getLastStepVehicleIDs("P_in"))
    # setSpeed is persistent in TraCI. A final red-reference brake can carry a
    # vehicle just beyond the approach boundary; release that override on the
    # next tick so it clears under SUMO's ordinary yielding rules. Otherwise it
    # remains at speed zero even after a teleport onto an outgoing road.
    overrides = conn.__dict__.setdefault('_nchu_parking_overrides', set())
    if overrides:
        live = set(conn.vehicle.getIDList())
        for vehicle in overrides - vehicles:
            if vehicle in live:
                conn.vehicle.setSpeed(vehicle, -1)
        overrides.intersection_update(vehicles)
    if not vehicles:
        return held
    # At the L-shaped access, a main-road vehicle turning into the parking lot
    # sweeps across the exit mouth. Keep exiting motorcycles behind the buffer
    # until that maneuver finishes; a reference green grants no priority here.
    entry_occupied = any(conn.vehicle.getRoadID(vehicle).startswith(":")
                         and conn.vehicle.getRoute(vehicle)[-1] == "P_out"
                         for vehicle in conn.vehicle.getIDList())
    for vehicle in vehicles:
        dest = conn.vehicle.getRoute(vehicle)[-1]
        if dest not in ("E_out", "W_out", "N_out"):
            raise ValueError("Forbidden parking exit destination")
        if reference_green(conn, dest) and not entry_occupied:
            conn.vehicle.setSpeed(vehicle, -1)
            overrides.discard(vehicle)
        else:
            lane = conn.vehicle.getLaneID(vehicle)
            remaining = conn.lane.getLength(lane) - conn.vehicle.getLanePosition(vehicle)
            # A 6 m reaction buffer avoids crossing the line on a red
            # reference while preserving the default safe deceleration checks.
            limit = max(0.0, (remaining - 6.0) / 2.0)
            conn.vehicle.setSpeed(vehicle, limit)
            overrides.add(vehicle)
            held += 1
    return held


def run(cmd, directory):
    cmd = [*cmd, *pedestrian_options()]
    directory = Path(directory).resolve()
    previous = Path.cwd()
    conn = None
    held_steps = 0
    exits = {dest: 0 for dest in ("E_out", "W_out", "N_out")}
    red_entries = 0
    clearance_extensions = 0
    try:
        os.chdir(directory)
        label = uuid4().hex
        traci.start(cmd, label=label)
        conn = traci.getConnection(label)
        crossings = [edge.get("id") for edge in ET.parse(directory / "gate.net.xml").findall("edge[@function='crossing']")]
        end = conn.simulation.getEndTime()
        while conn.simulation.getTime() < end and conn.simulation.getMinExpectedNumber() > 0:
            # Match GateEnv's pedestrian interlock: the nominal all-red stage
            # may finish only after people have cleared every crossing.
            if conn.trafficlight.getPhase("gate") % 4 == 3 and any(
                    conn.edge.getLastStepPersonIDs(edge) for edge in crossings):
                conn.trafficlight.setPhaseDuration("gate", 2)
                clearance_extensions += 1
            waiting = {v: (conn.vehicle.getRoute(v)[-1],
                           reference_green(conn, conn.vehicle.getRoute(v)[-1]))
                       for v in conn.edge.getLastStepVehicleIDs("P_in")}
            held_steps += apply_parking_gate(conn)
            conn.simulationStep()
            live = set(conn.vehicle.getIDList())
            for vehicle, (destination, green) in waiting.items():
                if vehicle in live and conn.vehicle.getRoadID(vehicle) != "P_in":
                    exits[destination] += 1
                    red_entries += int(not green)
    finally:
        if conn is not None:
            conn.close()
        os.chdir(previous)
    (directory / "parking_control.json").write_text(json.dumps({
        "behavior": "reference green plus unsignalized yielding", "held_vehicle_steps": held_steps,
        "exit_entries": exits, "red_reference_entries": red_entries,
        "clearance_extension_steps": clearance_extensions
    }, indent=2) + "\n", encoding="utf-8")
    if red_entries:
        raise RuntimeError("Parking vehicle entered junction against its reference light")
