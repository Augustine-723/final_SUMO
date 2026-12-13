"""Network, routing and unsignalized parking regression checks (no training)."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nchu_demand import ROOT, load_counts
from nchu_scenario import network, simulate
from nchu_env import Signal
from nchu_parking import apply_parking_gate


class LayoutTests(unittest.TestCase):
    def test_exit_waits_for_main_road_vehicle_turning_into_parking(self):
        vehicle = Mock()
        vehicle.getIDList.return_value = ("exit", "entry")
        vehicle.getRoadID.side_effect = lambda v: "P_in" if v == "exit" else ":gate_turn"
        vehicle.getRoute.side_effect = lambda v: ("P_in", "N_out") if v == "exit" else ("S_in", "P_out")
        vehicle.getLaneID.return_value = "P_in_1"
        vehicle.getLanePosition.return_value = 24
        edge, lane = Mock(), Mock()
        edge.getLastStepVehicleIDs.return_value = ("exit",)
        lane.getLength.return_value = 30
        conn = SimpleNamespace(vehicle=vehicle, edge=edge, lane=lane)
        with patch("nchu_parking.reference_green", return_value=True):
            self.assertEqual(apply_parking_gate(conn), 1)
            vehicle.setSpeed.assert_called_with("exit", 0)
            vehicle.getRoadID.side_effect = lambda v: "P_in" if v == "exit" else "P_out"
            self.assertEqual(apply_parking_gate(conn), 0)
            vehicle.setSpeed.assert_called_with("exit", -1)

    def test_image_geometry_preserves_parking_bend_and_level_south_stop(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            network(out)
            net = ET.parse(out / "gate.net.xml")
            gate = net.find("junction[@id='gate']")
            origin = float(gate.get("x")), float(gate.get("y"))

            def points(lane):
                return [(float(p.split(",")[0]) - origin[0], float(p.split(",")[1]) - origin[1])
                        for p in lane.get("shape").split()]

            # Both incoming car lanes end at the same horizontal boundary;
            # their approach directions are also nearly north/south.
            lanes = net.findall("edge[@id='S_in']/lane")[1:]
            ends = [points(lane)[-1] for lane in lanes]
            self.assertLess(max(y for x, y in ends) - min(y for x, y in ends), 0.03)
            for lane in lanes:
                before, stop = points(lane)[-2:]
                self.assertLess(abs(stop[0] - before[0]) / (stop[1] - before[1]), 0.02)
            crossing = next(e for e in net.findall("edge[@function='crossing']")
                            if "S_in" in e.get("crossingEdges").split())
            crossing_points = points(crossing.find("lane"))
            self.assertAlmostEqual(crossing_points[0][1], crossing_points[-1][1], places=2)
            self.assertGreater(crossing_points[0][1] - ends[0][1], 2.0)

            # The final northbound parking leg remains outside the junction;
            # auto junction generation previously swallowed this whole bend.
            parking = points(net.find("edge[@id='P_in']/lane[@index='1']"))
            before, mouth = parking[-2:]
            self.assertAlmostEqual(before[0], mouth[0], places=2)
            self.assertGreater(mouth[1] - before[1], 10.0)
            self.assertLess(parking[0][0], before[0] - 30)
            self.assertLess(mouth[0], min(x for x, y in ends) - 10)

    def test_lanes_permissions_turns_and_signals(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            network(out)
            net = ET.parse(out / "gate.net.xml")
            for arm, count in zip("NESWP", (2, 1, 2, 1, 1)):
                for side in ("in", "out"):
                    lanes = net.findall(f"edge[@id='{arm}_{side}']/lane")
                    motor = [l for l in lanes if "motorcycle" in l.get("allow", "").split()]
                    self.assertEqual(len(motor), count + (arm in "EW"))
                    if arm == "P":
                        self.assertTrue(all("passenger" not in l.get("allow", "") for l in motor))
                    elif arm in "EW":
                        passenger = [l for l in motor if "passenger" in l.get("allow", "").split()]
                        self.assertEqual(len(passenger), 1)
                        self.assertEqual(float(motor[0].get("width")), 1.6)
                        self.assertNotIn("passenger", motor[0].get("allow", "").split())
            links = net.findall("connection")
            parking = [c for c in links if c.get("from") == "P_in" and c.get("to").endswith("_out")]
            self.assertEqual({c.get("to") for c in parking}, {"N_out", "E_out", "W_out"})
            self.assertTrue(all(c.get("tl") is None for c in parking))
            self.assertEqual({c.get("fromLane") for c in links
                              if c.get("from") == "W_in" and c.get("to") == "P_out"}, {"1"})
            self.assertTrue(all(c.get("tl") == "gate" for c in links
                                if c.get("to") == "P_out" and c.get("from").endswith("_in")))
            Signal(net)  # validates all eight clearance stages and main green groups
            gate = net.find("junction[@id='gate']")
            # Parking connectors must have geometric foes, including crossings.
            crossing_lanes = {e.find("lane").get("id") for e in net.findall("edge[@function='crossing']")}
            internal = gate.get("intLanes").split()
            for c in parking:
                request = gate.find(f"request[@index='{internal.index(c.get('via'))}']")
                foes = request.get("foes")[::-1]
                self.assertIn("1", foes)
                self.assertTrue(any(foes[i] == "1" for i, lane in enumerate(internal) if lane in crossing_lanes))

    def test_all_movements_with_parking_and_pedestrians(self):
        for seed in (7, 42, 101):
            with self.subTest(seed=seed):
                self.check_movements(seed)

    def check_movements(self, seed):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            counts = out / "all-turns.csv"
            counts.write_bytes((ROOT / "data/nchu/parking_layout_synthetic.csv").read_bytes())
            simulate(counts, out, seed, False)
            report = json.loads((out / "parking_control.json").read_text())
            self.assertEqual(report["exit_entries"], {"E_out": 6, "W_out": 6, "N_out": 6})
            self.assertEqual(report["red_reference_entries"], 0)
            self.assertGreater(report["held_vehicle_steps"], 0)
            self.assertEqual(json.loads((out / "summary.json").read_text())["verified_crossings"], 48)
            # Optional P counts must be explicit and complete when supplied.
            text = counts.read_text()
            counts.write_text("\n".join(text.splitlines()[:-1]) + "\n")
            with self.assertRaises(ValueError):
                load_counts(counts)


if __name__ == "__main__":
    unittest.main()
