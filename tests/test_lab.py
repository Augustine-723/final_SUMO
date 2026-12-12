"""Control centre v2 regression checks."""

import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from control_features import StudyEnv, WalkSignal
from control_report import summarize
from control_video import movement
from nchu_scenario import network


class LabTests(unittest.TestCase):
    def test_exclusive_display(self):
        with TemporaryDirectory() as tmp:
            network(Path(tmp))
            signal = WalkSignal(ET.parse(Path(tmp) / "gate.net.xml"))
        trace = []
        for second in range(42):
            signal.advance(1, second < 37)
            trace.append(signal.display)
        self.assertEqual(trace.count(signal.walk_state), 10)
        self.assertEqual(signal.walk_state, "r" * 12 + "G" * 4)
        self.assertTrue(all(x[12:] == "rrrr" for x in trace if x != signal.walk_state))
        self.assertTrue(all(x == "r" * 16 for x in trace[30:37]))
        self.assertEqual(trace[37], signal.states[4])

    def test_paired_reward(self):
        path = ROOT / "data/nchu/offpeak_synthetic.csv"
        env = StudyEnv(path, extended=True, balanced=True, exclusive=True)
        try:
            obs, _ = env.reset(seed=701)
            self.assertEqual(obs.shape, (28,))
            for _ in range(10):
                old = env.queue_sum
                obs, reward, *_ = env.step(1)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertLessEqual(reward, old - env.queue_sum)
        finally:
            env.close()

    def test_movement(self):
        self.assertEqual(
            movement([(8, -0.4, 0, "car"), (9, 0.01, 0, "car"), (11, 0, 0.4, "car")]),
            [8, "W", "S", "car"],
        )
        self.assertIsNone(movement([(0, -0.4, 0, "car"), (3, 0.4, 0, "car")]))

    def test_matrix(self):
        with (ROOT / "experiments/control/episodes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(summarize(rows, 20)), 35)
        rows[0]["route_sha256"] = "different"
        with self.assertRaises(ValueError):
            summarize(rows, 20)
