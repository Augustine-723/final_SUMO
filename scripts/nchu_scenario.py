"""Build the NCHU junction and run a count-conserving fixed-time simulation."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from nchu_demand import ARMS, ROOT, load_counts, routes, write_xml


def network(out, layout=None):
    layout = json.loads((Path(layout) if layout else ROOT / "sumo/nchu/layout.json").read_text(encoding="utf-8"))
    if any(layout["lanes_per_direction"][a] != n for a, n in zip("NESWP", (2, 1, 2, 1, 1))):
        raise ValueError("Required layout: N/S two car lanes, E/W one car lane, P one motorcycle lane")
    dimensions = [*layout["lane_width_m"].values(), layout["shoulder_width_m"],
                  layout["sidewalk_width_m"], layout["crossing_width_m"]]
    if any(value <= 0 for value in dimensions) or layout["parking_shape_m"][0] != [0, 0]:
        raise ValueError("Widths must be positive and the parking shape must start at gate [0, 0]")
    waiting_policy = layout.get('internal_waiting_policy', 'approach')
    if waiting_policy not in ('approach', 'automatic'):
        raise ValueError('internal_waiting_policy must be approach or automatic')
    (out / "layout-used.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    nodes = ET.Element("nodes")
    edges = ET.Element("edges")
    crossings = ET.Element("connections")
    gate = ET.SubElement(nodes, "node", id="gate", x="0", y="0", type="traffic_light")
    if layout.get("junction_shape_m"):
        gate.set("shape", " ".join(f"{x},{y}" for x, y in layout["junction_shape_m"]))
    shapes = {a: [] for a in ARMS}
    with (ROOT / "sumo/nchu/geometry.csv").open() as stream:
        for row in csv.DictReader(stream):
            lat, lon = float(row["latitude"]), float(row["longitude"])
            x = math.radians(lon - 120.6751494) * 6371000 * math.cos(math.radians(24.1241218))
            y = math.radians(lat - 24.1241218) * 6371000
            point = (f"{x:.2f}", f"{y:.2f}")
            points = shapes[row["arm"]]
            if not points or points[-1] != point:
                points.append(point)
    shapes["P"] = [(str(x), str(y)) for x, y in layout["parking_shape_m"]]
    for arm, points in shapes.items():
        x, y = points[-1]
        ET.SubElement(nodes, "node", id=arm, x=x, y=y)
        for side, origin, dest, coords in (("in", arm, "gate", points[::-1]), ("out", "gate", arm, points)):
            edge = ET.SubElement(edges, "edge", {"id": f"{arm}_{side}", "from": origin, "to": dest,
                          "numLanes": str(layout["lanes_per_direction"][arm] + (arm in "EW")),
                          "width": str(layout["lane_width_m"][arm]),
                          "allow": "motorcycle pedestrian" if arm == "P" else "passenger motorcycle pedestrian",
                          "priority": "1" if arm == "P" else "3", "sidewalkWidth": str(layout["sidewalk_width_m"]),
                          "speed": str(layout["parking_speed_m_s"] if arm == "P" else layout["road_speed_m_s"]),
                          "shape": " ".join(",".join(p) for p in coords)})
            if arm in "EW":
                # Computational shoulder strip, never a second passenger lane.
                ET.SubElement(edge, "lane", index="0", allow="motorcycle",
                              width=str(layout["shoulder_width_m"]))
                ET.SubElement(edge, "lane", index="1", allow="passenger motorcycle",
                              width=str(layout["lane_width_m"][arm]))
        crossing = ET.SubElement(crossings, "crossing", node="gate", edges=f"{arm}_in {arm}_out",
                                 width=str(layout["crossing_width_m"]))
        custom = layout.get("crossing_shapes_m", {}).get(arm)
        if custom:
            crossing.set("shape", " ".join(f"{x},{y}" for x, y in custom))
    # Explicit lane connections: outer lane right/through, inner lane left/through.
    # P is a minor, unsignalized motorcycle access, never an exit into campus.
    for arm in "NESWP":
        for dest in ("NEW" if arm == "P" else ARMS.replace(arm, "") + "P"):
            n = layout["lanes_per_direction"][arm] + (arm in "EW")
            direction = (ARMS.index(dest) - ARMS.index(arm)) % 4 if arm != "P" and dest != "P" else None
            if arm == "S" and dest == "P":
                direction = 1
            lanes = list(range(n)) if direction == 2 else [n - 1 if direction == 1 or arm in "EW" else 0]
            if arm in "EW" and (direction == 3 or (arm == "W" and dest == "P")):
                lanes.append(0)
            if arm == "W" and dest == "P":
                lanes = [0]
            for lane in lanes:
                # sidewalkWidth inserts lane 0; motor lanes start at 1.
                attrs = {"from": f"{arm}_in", "to": f"{dest}_out", "fromLane": str(lane + 1),
                         "toLane": str(2 if dest in "EW" else 1 + min(lane, layout["lanes_per_direction"][dest] - 1))}
                if arm in "EW" and dest in "EW" and lane == 0:
                    attrs["toLane"] = "1"
                if arm == "P":
                    attrs["uncontrolled"] = "true"
                elif waiting_policy == 'approach':
                    # A short internal waiting segment can put the front of a
                    # turning vehicle on the entry crossing. Gap acceptance
                    # belongs at the approach stop line in this compact layout.
                    # Keep internal lanes and all foe/yield relations; only
                    # remove the intermediate waiting junction (contPos=0).
                    attrs['contPos'] = '0'
                ET.SubElement(crossings, "connection", attrs)
    # Turning from the car lane crosses the motorcycle shoulder. These sibling
    # movements need an explicit yielding relation, including W -> parking.
    for arm, through, turns in (("W", "E", "SP"), ("E", "W", "N")):
        for turn in turns:
            ET.SubElement(crossings, "prohibition", prohibitor=f"{arm}_in->{through}_out",
                          prohibited=f"{arm}_in->{turn}_out")
    for element, name in ((nodes, "nodes.xml"), (edges, "edges.xml"), (crossings, "connections.xml")):
        write_xml(element, out / name)
    subprocess.run(["netconvert", "-n", "nodes.xml", "-e", "edges.xml", "-x", "connections.xml",
                    "--no-turnarounds", "--tls.green.time", "25", "--tls.yellow.time", "3",
                    "--tls.allred.time", "2", "-o", "gate.net.xml"], cwd=out, check=True)
    net = ET.parse(out / "gate.net.xml")
    links = {(c.get("from"), c.get("to")) for c in net.findall("connection")}
    if any((f"{a}_in", f"{b}_out") not in links for a in ARMS for b in ARMS if a != b):
        raise ValueError("Missing turning movement")
    # Generate the phase source from assigned link indices, then feed it back to
    # netconvert so right-of-way foes are computed for this exact program.
    logic = ET.Element("additional")
    tls = ET.SubElement(logic, "tlLogic", id="gate", type="static", programID="0", offset="0")
    controlled = net.findall("connection[@tl='gate']")
    size = 1 + max(int(c.get("linkIndex")) for c in controlled)
    crossing_arms = {e.get("id"): e.get("crossingEdges").split()[0][0]
                     for e in net.findall("edge[@function='crossing']")}
    for group in ("EW", "NS"):
        # Keep netconvert's major/minor ordering for opposing turns. Making all
        # streams minor removes the priority needed to resolve their conflicts.
        automatic = next(p.get("state") for p in net.findall("tlLogic/phase")
                         if all(any(p.get("state")[int(c.get("linkIndex"))] in "gG"
                                    for c in controlled if c.get("from") == f"{a}_in") for a in group))
        for stage, duration in enumerate((20, 5, 3, 2)):
            state = ["r"] * size
            for c in controlled:
                src = c.get("from")
                if src.endswith("_in"):
                    if src[0] in group:
                        state[int(c.get("linkIndex"))] = automatic[int(c.get("linkIndex"))] if stage < 2 else "y" if stage == 2 else "r"
                        if c.get("to") == "P_out" and stage < 2:
                            state[int(c.get("linkIndex"))] = "g"
                else:
                    crossing_arm = crossing_arms.get(src, crossing_arms.get(c.get("to")))
                    if crossing_arm and stage == 0 and crossing_arm not in group:
                        state[int(c.get("linkIndex"))] = "G"
            ET.SubElement(tls, "phase", duration=str(duration), state="".join(state))
    write_xml(logic, out / "signals.tll.xml")
    subprocess.run(["netconvert", "-n", "nodes.xml", "-e", "edges.xml", "-x", "connections.xml",
                    "--no-turnarounds", "--tllogic-files", "signals.tll.xml",
                    "-o", "gate.net.xml"], cwd=out, check=True)
    net = ET.parse(out / "gate.net.xml")
    if len(net.findall("tlLogic")) != 1 or len(net.findall("edge[@function='crossing']")) != 5:
        raise ValueError("Expected one controller and five crossings (including parking access)")
    if any(c.get("tl") for c in net.findall("connection[@from='P_in']")):
        raise ValueError("Parking exit must remain unsignalized")


def verify_crossings(out):
    net = ET.parse(out / "gate.net.xml")
    crossings = {e.get("id"): e.get("crossingEdges").split()[0].split("_")[0]
                 for e in net.findall("edge[@function='crossing']")}
    people = ET.parse(out / "gate.rou.xml").findall("person")
    expected = {p.get("id"): p.find("walk").get("edges").split("_")[0] for p in people}
    seen = set()
    with gzip.open(out / "trace.xml.gz") as trace:
        for _, step in ET.iterparse(trace):
            if step.tag != "timestep":
                continue
            for p in step.findall("person"):
                arm = crossings.get(p.get("edge"))
                if arm:
                    if expected[p.get("id")] != arm:
                        raise ValueError("Pedestrian used a different crossing")
                    seen.add(p.get("id"))
            step.clear()
    if seen != set(expected):
        raise ValueError("Missing pedestrian crossing traversal")
    return len(seen)


def simulate(counts, out, seed, gui, layout=None):
    bins = load_counts(counts)
    out.mkdir(parents=True, exist_ok=True)
    network(out, layout)
    routes(bins, seed, out / "gate.rou.xml", out / "gate.net.xml")
    config = ET.Element("configuration")
    inputs = ET.SubElement(config, "input")
    ET.SubElement(inputs, "net-file", value="gate.net.xml")
    ET.SubElement(inputs, "route-files", value="gate.rou.xml")
    ET.SubElement(ET.SubElement(config, "time"), "step-length", value="0.2")
    write_xml(config, out / "gate.sumocfg")
    cmd = ["sumo-gui" if gui else "sumo", "-c", "gate.sumocfg", "--seed", str(seed),
           "--end", str(len(bins) * 900 + 900), "--tripinfo-output", "trips.xml",
           "--fcd-output", "trace.xml.gz",
           "--collision.action", "warn", "--statistic-output", "statistics.xml",
           "--collision.check-junctions", "true",
           "--no-step-log", "true"]
    if gui:
        cmd.extend(["--start", "--quit-on-end"])
    from nchu_parking import run
    run(cmd, out)
    trips = ET.parse(out / "trips.xml")
    completed = Counter(t.get("vType") for t in trips.findall("tripinfo"))
    people = trips.findall("personinfo")
    completed["pedestrian"] = sum(float(p.find("walk").get("arrival")) >= 0 for p in people)
    expected = Counter()
    for bucket in bins.values():
        for (_, _, mode), count in bucket.items():
            expected[mode] += count
    stats = ET.parse(out / "statistics.xml")
    with counts.open(encoding="utf-8-sig") as stream:
        origin = next(csv.DictReader(stream))
    result = {"basis": origin["basis"], "source": origin["source"],
              "input_sha256": hashlib.sha256(counts.read_bytes()).hexdigest(),
              "verified_crossings": verify_crossings(out),
              "vehicle_wait_mean_s": float(stats.find("vehicleTripStatistics").get("waitingTime")),
              "seed": seed, "input": counts.name, "expected": dict(expected),
              "completed": dict(completed), "teleports": int(stats.find("teleports").get("total")),
              "person_teleports": int(stats.find("personTeleports").get("total")) if stats.find("personTeleports") is not None else 0,
              "collisions": int(stats.find("safety").get("collisions"))}
    if completed != expected or result["teleports"] or result["collisions"] or result["person_teleports"]:
        raise RuntimeError(f"Failed scenario checks: {result}")
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--layout", type=Path, help="Override adjustable geometry/lane assumptions JSON")
    args = parser.parse_args()
    simulate(args.counts, args.out, args.seed, args.gui, args.layout)
