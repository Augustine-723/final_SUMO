import csv
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from residual import dispatch, update
from residual_report import summarize


class ResidualTests(unittest.TestCase):
    def test_eligibility(self):
        env = SimpleNamespace(
            signal=SimpleNamespace(phase=0, elapsed=15),
            queues=[0, 0, 0, 0],
            vehicles=[2, 0, 0, 0],
            action_masks=lambda: [True, True],
        )
        self.assertEqual(dispatch(env, "Trend", {})[:2], (0, 1))
        key = dispatch(env, "ResidualQ", {})[2]
        row = {"visits": [3, 10], "q": [-5.0, -1.0]}
        self.assertEqual(dispatch(env, "ResidualQ", {key: row})[1], 0)
        row["visits"][0] += 1
        self.assertEqual(dispatch(env, "ResidualQ", {key: row})[1], 1)
        env.queues = [2, 0, 0, 0]
        self.assertEqual(dispatch(env, "ResidualQ", {key: row}), (1, 1, None))
        env.queues = [0] * 4
        env.action_masks = lambda: [True, False]
        self.assertEqual(dispatch(env, "Trend", {}), (0, 0, None))

    def test_discount(self):
        row = {"visits": [0, 0], "q": [0.0, 0.0]}
        update(row, 1, -3.0, 0.5, -2.0)
        self.assertEqual(row, {"visits": [0, 1], "q": [0.0, -4.0]})

    def test_pairing(self):
        with (ROOT / "experiments/residual/episodes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 200)
        self.assertEqual(len(summarize(rows)), 96)
        rows[0]["route_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_confirmation(self):
        with (ROOT / "experiments/residual/confirm/episodes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 200)
        summary = summarize(rows, True)
        self.assertEqual(len(summary), 12)
        self.assertEqual(summary[0]["runs"], 100)
        with self.assertRaises(ValueError):
            summarize(rows)
