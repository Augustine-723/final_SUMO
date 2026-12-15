import copy
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from xml.etree import ElementTree as ET

from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nchu_demand import ROOT, load_counts, load_directions, routes
from nchu_env import GateEnv
from nchu_field import import_survey
from nchu_research_metrics import ResearchMetrics, reward_from_components
from nchu_research_run import run
from nchu_scenario import network
from nchu_signal_plan import SignalPlan, SignalLinks, ReplaySignal
from nchu_synthetic_research import create


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        create(cls.root / "fixture")
        cls.prepared = cls.root / "fixture/prepared"
        cls.net_dir = cls.root / "network"
        cls.net_dir.mkdir()
        network(cls.net_dir)
        cls.net = ET.parse(cls.net_dir / "gate.net.xml")
        cls.plan_doc = json.loads((cls.prepared / "signal_plan.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_independent_timing_grid_flashing_conflicts_and_finite_end(self):
        plan = SignalPlan(self.plan_doc)
        self.assertEqual(plan.document["basis"], "synthetic")
        self.assertEqual(plan.at_tick(0)["veh_E"], "green")
        self.assertEqual(plan.at_tick(0)["ped_N"], "red")
        self.assertEqual(plan.at_tick(15)["ped_N"], "green")  # 3 s, not a 5 s decision point
        with self.assertRaises(ValueError):
            plan.at_tick(plan.duration_ticks)
        for edit in ("missing_initial", "duplicate", "off_grid", "unknown", "flash_policy", "vehicle_conflict"):
            doc = copy.deepcopy(self.plan_doc)
            if edit == "missing_initial":
                doc["events"] = [e for e in doc["events"] if not (e["signal_id"] == "ped_N" and e["elapsed_s"] == 0)]
            elif edit == "duplicate":
                doc["events"].append(doc["events"][0].copy())
            elif edit == "off_grid":
                doc["events"][0]["elapsed_s"] = 0.1
            elif edit == "unknown":
                doc["events"][0]["state"] = "unknown"
            elif edit == "flash_policy":
                doc["flashing_policy"] = None
            else:
                next(e for e in doc["events"] if e["signal_id"] == "veh_N" and e["elapsed_s"] == 0)["state"] = "green"
                doc["events"] = [e for e in doc["events"] if not (e["signal_id"] == "veh_N" and e["elapsed_s"] == 28)]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                SignalPlan(doc)
        ReplaySignal(plan, SignalLinks(self.net))
        doc = copy.deepcopy(self.plan_doc)
        next(e for e in doc["events"] if e["signal_id"] == "ped_E" and e["elapsed_s"] == 0)["state"] = "green"
        doc["events"] = [e for e in doc["events"] if not (e["signal_id"] == "ped_E" and e["elapsed_s"] == 32)]
        with self.assertRaisesRegex(ValueError, "through movement"):
            ReplaySignal(SignalPlan(doc), SignalLinks(self.net))

    def test_import_rejects_missing_duplicate_and_forbidden_counts(self):
        import shutil
        for case in ("blank", "duplicate", "forbidden", "incomplete_ped", "no_source"):
            folder = self.root / case
            shutil.copytree(self.root / "fixture/raw", folder)
            name = "pedestrian_counts.csv" if case == "incomplete_ped" else "parking_counts.csv"
            with (folder / name).open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            if case == "blank":
                rows[0]["count"] = ""
            elif case == "duplicate":
                rows.append(rows[0].copy())
            elif case == "forbidden":
                rows[0].update(arm="P", exit="S")
            elif case == "incomplete_ped":
                rows.pop()
            else:
                rows[0]["source"] = ""
            with (folder / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.subTest(case=case), self.assertRaises(ValueError):
                import_survey(folder, self.root / (case + "_prepared"), "synthetic_async_v1", "synthetic", "clearance_only")
        with self.assertRaises(ValueError):
            import_survey(ROOT / "data/nchu/field_templates", self.root / "blank_template", "unknown", "observed")

    def test_bidirectional_counts_and_route_conservation(self):
        bins = load_counts(self.prepared / "counts.csv")
        directions = load_directions(self.prepared / "pedestrian_directions.json", bins)
        for start, arm in directions:
            self.assertEqual(directions[start, arm], (6, 6))
        # Unequal directions exercise the reverse route, not merely the total.
        directions[0, "S"] = (1, 11)
        route_file = self.root / "directions.rou.xml"
        routes(bins, 42, route_file, self.net_dir / "gate.net.xml", directions)
        traffic = ET.parse(route_file)
        self.assertEqual(len(traffic.findall("vehicle")), 186)
        self.assertEqual(len(traffic.findall("person")), 48)
        south = [p.find("walk").get("edges") for p in traffic.findall("person") if p.find("walk").get("edges").startswith("S_")]
        self.assertEqual(sum(edges.startswith("S_out") for edges in south), 11)
        bad = json.loads((self.prepared / "pedestrian_directions.json").read_text())
        bad[0]["forward"] = 99
        path = self.root / "bad_directions.json"
        path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            load_directions(path, bins)

    def test_import_preserves_asymmetric_south_and_west_directions(self):
        import shutil
        folder = self.root / "asymmetric"
        shutil.copytree(self.root / "fixture/raw", folder)
        path = folder / "pedestrian_counts.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            if row["crossing"] == "S":
                row["count"] = "1" if row["from_side"] == "east" else "11"
            elif row["crossing"] == "W":
                row["count"] = "3" if row["from_side"] == "south" else "9"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        prepared = self.root / "asymmetric_prepared"
        import_survey(folder, prepared, "synthetic_async_v1", "synthetic", "clearance_only")
        directions = load_directions(prepared / "pedestrian_directions.json", load_counts(prepared / "counts.csv"))
        self.assertEqual(directions[0, "S"], (1, 11))
        self.assertEqual(directions[0, "W"], (3, 9))

    def test_signal_only_import_needs_no_counts_and_preserves_basis(self):
        import shutil
        folder = self.root / "signals_only_raw"
        folder.mkdir()
        for name in ("sessions.csv", "signal_events.csv"):
            shutil.copy2(self.root / "fixture/raw" / name, folder / name)
        session_path = folder / "sessions.csv"
        text = session_path.read_text().replace("09:00:00+08:00", "09:00:13+08:00")
        session_path.write_text(text)
        out = self.root / "signals_only_prepared"
        manifest = import_survey(folder, out, "synthetic_async_v1", "synthetic", "clearance_only", signals_only=True)
        self.assertFalse(manifest["counts_exported"])
        self.assertFalse((out / "counts.csv").exists())
        self.assertEqual(SignalPlan.load(out / "signal_plan.json").document["basis"], "synthetic")
        with self.assertRaisesRegex(ValueError, "relabeled observed"):
            import_survey(folder, self.root / "bad_basis", "synthetic_async_v1", "observed", "clearance_only", signals_only=True)

    def test_shared_pedestrian_program_and_common_finite_duration(self):
        env = GateEnv(self.prepared / "counts.csv", reward_profile="balanced_wait",
                      pedestrian_plan=self.prepared / "signal_plan.json")
        try:
            self.assertEqual(env.horizon, 1800)
            env.reset(seed=42)
            _, _, _, _, info = env.step(0)
            self.assertFalse(info["action_ignored_for_replay"])
            self.assertEqual(env.nominal_channels["ped_N"], "green")
            self.assertEqual(env.nominal_channels["ped_E"], "red")
        finally:
            env.close()
        with self.assertRaisesRegex(ValueError, "duration must match"):
            GateEnv(self.prepared / "counts.csv", reward_profile="balanced_wait",
                    pedestrian_plan=self.prepared / "signal_plan.json", horizon_s=1805)

    def test_hand_calculated_wait_costs_include_internal_parking_and_backlog(self):
        traffic = ET.fromstring('''<routes>
          <vehicle id="parked" depart="0" type="motorcycle"><route edges="P_in N_out"/></vehicle>
          <vehicle id="turning" depart="0" type="car"><route edges="N_in S_out"/></vehicle>
          <vehicle id="pending" depart="0" type="car"><route edges="E_in W_out"/></vehicle>
          <vehicle id="future" depart="100" type="car"><route edges="S_in N_out"/></vehicle>
          <person id="waiting"><walk edges="N_in :gate_c0 N_out"/></person>
          <person id="crossing"><walk edges="E_in :gate_c1 E_out"/></person>
          <person id="walking"><walk edges="S_in :gate_c2 S_out"/></person>
        </routes>''')
        tracker = ResearchMetrics(self.net, ET.ElementTree(traffic))
        veh, ped, edge, simulation = Mock(), Mock(), Mock(), Mock()
        simulation.getTime.return_value = 0.2
        simulation.getDepartedIDList.return_value = ("parked", "turning")
        veh.getIDList.return_value = ("parked", "turning")
        veh.getSpeed.return_value = 0
        veh.getRoadID.side_effect = lambda v: "P_in" if v == "parked" else ":gate_turn"
        veh.getLaneID.return_value = ":gate_turn_0"
        edge.getLastStepVehicleIDs.side_effect = lambda e: ("parked",) if e == "P_in" else ()
        edge.getLastStepHaltingNumber.side_effect = lambda e: int(e == "P_in")
        crossing_e = tracker.crossings.keys()
        crossing_e = next(e for e in crossing_e if tracker.crossings[e] == "E")
        ped.getIDList.return_value = ("waiting", "crossing", "walking")
        ped.getRoadID.side_effect = lambda p: crossing_e if p == "crossing" else "N_in" if p == "waiting" else "S_in"
        ped.getSpeed.side_effect = lambda p: 1 if p == "walking" else 0
        channels = {f"{kind}_{a}": "red" for kind in ("veh", "ped") for a in "NESW"}
        costs = tracker.sample(SimpleNamespace(vehicle=veh, person=ped, edge=edge, simulation=simulation), channels)
        self.assertAlmostEqual(costs["vehicle_stopped_s"], 0.4)
        self.assertAlmostEqual(costs["departure_delay_s"], 0.2)
        self.assertAlmostEqual(costs["pedestrian_wait_s"], 0.2)
        self.assertAlmostEqual(reward_from_components("balanced_wait", costs), -0.8)
        self.assertEqual(tracker.snapshot["P"]["queue"], 1)
        self.assertEqual(tracker.person_wait["crossing"], 0)
        self.assertNotIn("future", tracker.due)
        observation = tracker.observation(channels, 0.2, 1800, "balanced_wait")
        self.assertEqual(len(observation), 65)
        self.assertGreater(observation[ResearchMetrics.observation_names().index("P_queue")], 0)
        self.assertTrue(tracker.summary()["effective_vehicle_wait_by_origin"]["P"]["mean_s"] > 0)

    def test_safety_interlock_logs_both_vehicle_and_new_walk_holds(self):
        links = SignalLinks(self.net)
        plan = SignalPlan(self.plan_doc)
        before = links.compile(plan.at_tick(0))
        requested = links.compile(plan.at_tick(15))
        foe_lane = next(lane for lane, arms in links.internal_foe_crossings.items() if "N" in arms)
        actual, held = links.protect(requested, set(), {foe_lane}, before)
        self.assertIn("ped_N", held)
        self.assertNotEqual(actual, requested)
        after, held = links.protect(requested, set(), set(), actual)
        self.assertEqual(after, requested)
        requested = links.compile(plan.at_tick(140))  # 28 s, NS starts
        actual, held = links.protect(requested, {"N"}, set(), after)
        self.assertIn("veh_N", held)
        self.assertNotEqual(actual, requested)

    def test_interlock_stop_has_three_second_yellow_and_two_second_red(self):
        from nchu_signal_plan import SafetyTransitions
        links = SignalLinks(self.net)
        channels = {f'{kind}_{a}': 'red' for kind in ('veh', 'ped') for a in 'NESW'}
        channels.update(veh_E='green', veh_W='green')
        previous = links.compile(channels)
        channels.update(ped_E='green', ped_W='green')
        requested = links.compile(channels, strict=False)
        desired, _ = links.protect(requested, set('EW'))
        guard = SafetyTransitions(links)
        for t in range(26):
            actual, held = guard.apply(desired, previous)
            display = links.channels_from_state(actual)
            for arm in 'EW':
                self.assertEqual(display[f'veh_{arm}'], 'yellow' if t < 15 else 'red')
                self.assertEqual(display[f'ped_{arm}'], 'red' if t < 25 else 'green')
            previous = actual

    def test_conflicting_axis_waits_for_actual_clearance_and_internal_vehicles(self):
        from nchu_signal_plan import SafetyTransitions
        links = SignalLinks(self.net)
        channels = {f'{kind}_{a}': 'red' for kind in ('veh', 'ped') for a in 'NESW'}
        channels.update(veh_E='green', veh_W='green')
        previous = links.compile(channels)
        channels.update(veh_E='red', veh_W='red', veh_N='green', veh_S='green')
        desired = links.compile(channels)
        guard = SafetyTransitions(links)
        for t in range(27):
            actual, _ = guard.apply(desired, previous, {':committed_vehicle'} if t == 25 else set())
            display = links.channels_from_state(actual)
            self.assertEqual(display['veh_N'], 'red' if t < 26 else 'green')
            previous = actual

    def test_long_nominal_yellow_is_preserved_and_red_never_restarts_yellow(self):
        from nchu_signal_plan import SafetyTransitions
        links = SignalLinks(self.net)
        channels = {f'{kind}_{a}': 'red' for kind in ('veh', 'ped') for a in 'NESW'}
        channels.update(veh_E='green', veh_W='green')
        previous = links.compile(channels)
        channels.update(veh_E='yellow', veh_W='yellow')
        desired = links.compile(channels)
        guard = SafetyTransitions(links)
        for _ in range(25):  # 5 second nominal yellow, longer than minimum 3
            actual, _ = guard.apply(desired, previous)
            self.assertEqual(links.channels_from_state(actual)['veh_E'], 'yellow')
            previous = actual
        channels.update(veh_E='red', veh_W='red')
        red = links.compile(channels)
        for _ in range(10):
            previous, _ = guard.apply(red, previous)
            self.assertEqual(links.channels_from_state(previous)['veh_E'], 'red')
        actual, _ = guard.apply(desired, previous)
        self.assertEqual(links.channels_from_state(actual)['veh_E'], 'red')

    def test_research_gym_and_deterministic_short_replay(self):
        env = GateEnv(self.prepared / "counts.csv", reward_profile="balanced_wait",
                      signal_plan=self.prepared / "signal_plan.json",
                      pedestrian_directions=self.prepared / "pedestrian_directions.json")
        try:
            check_env(env, skip_render_check=True)
            trajectories = []
            for action in (0, 1):
                observation, info = env.reset(seed=42)
                rows = [info["route_sha256"]]
                for _ in range(3):
                    observation, reward, terminated, truncated, info = env.step(action)
                    self.assertFalse(terminated or truncated)
                    self.assertTrue(info["action_ignored_for_replay"])
                    rows.append((observation.tolist(), reward, info["step_reward_components"]))
                trajectories.append(rows)
            self.assertEqual(*trajectories)
        finally:
            env.close()

    def test_full_synthetic_replay_and_auditable_trace(self):
        out = self.root / "full_replay"
        result = run(self.prepared / "counts.csv", out,
                     signal_plan=self.prepared / "signal_plan.json",
                     pedestrian_directions=self.prepared / "pedestrian_directions.json")
        self.assertEqual(result["validation_errors"], [])
        self.assertEqual(result["verified_crossings"], 48)
        self.assertEqual(result["vehicle_arrivals"], 186)
        self.assertEqual(result["signal_basis"], "synthetic")
        self.assertGreater(result["safety_intervention_steps"], 0)
        self.assertEqual(result["replay_label"], "timing_with_safety_adjustment")
        with (out / "signal_trace.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 9000)
        self.assertEqual(rows[15]["time_s"], "3.0")
        self.assertEqual(rows[15]["ped_N"], "green")
        self.assertEqual(rows[0]["ped_N"], "red")
        self.assertTrue(any(r["requested_tls"] != r["actual_tls"] and r["held_signals"] for r in rows))
        self.assertAlmostEqual(result["episode_reward"], reward_from_components("balanced_wait", result["reward_components"]), places=5)


if __name__ == "__main__":
    unittest.main()
