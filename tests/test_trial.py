import csv
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from trial_report import audit, report


class TrialTest(unittest.TestCase):
    def setUp(self):
        with (ROOT / "experiments/control/trial/episodes.csv").open() as stream:
            self.rows = list(csv.DictReader(stream))

    def test_paired(self):
        self.assertEqual(len(self.rows), 475)
        rows = report(self.rows)
        self.assertEqual(len(rows), 192)
        for line in rows:
            if line["variant"] == "rule":
                self.assertEqual(line["delta"], 0)
            self.assertTrue(line["low"] <= line["high"])

    def test_reject_unpaired(self):
        self.rows[0]["route_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_reject_swapped_checkpoint(self):
        self.rows[1]["model_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            audit(self.rows)

    @unittest.skipUnless(find_spec("sb3_contrib"), "control dependencies required")
    def test_intervention(self):
        from control_trial import protect

        self.assertEqual(protect(0, [3, 0, 0, 0], [True, True]), 0)
        self.assertEqual(protect(0, [2, 0, 2, 0], [True, True]), 1)
        self.assertEqual(protect(0, [2, 0, 2, 0], [True, False]), 0)
        self.assertEqual(protect(1, [0, 5, 1, 0], [True, True]), 0)
