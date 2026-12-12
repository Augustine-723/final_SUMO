import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from residual_report import summarize


def read(folder, file):
    with (ROOT / "experiments/residual" / folder / file).open() as stream:
        return list(csv.DictReader(stream))


class HoldoutTests(unittest.TestCase):
    def test_complete_pairs(self):
        for name, size in [("holdout", 800), ("warmup", 150)]:
            rows = read(name, "episodes.csv")
            self.assertEqual(len(rows), size)
            result = summarize(rows, **{name: True})
            stored = read(name, "summary.csv")
            self.assertEqual(len(result), len(stored))
            for a, b in zip(result, stored, strict=True):
                self.assertEqual(a["method"], b["method"])
                for metric in (
                    "wait",
                    "ped",
                    "wait_low",
                    "wait_high",
                    "wait_worst",
                    "vehicle_teleports",
                ):
                    self.assertAlmostEqual(a[metric], float(b[metric]))
            rows[0]["route_sha256"] = "mismatch"
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                summarize(rows, **{name: True})

    def test_intervention(self):
        rows = read("diagnosis", "trace.csv")
        groups = {
            k: [r for r in rows if r["case"] == k]
            for k in ("Trend", "skip40", "first_two")
        }
        for case, group in groups.items():
            self.assertEqual(len(group), 121)
            for r in group:
                t = int(r["t"])
                switch = (
                    case == "Trend"
                    or (case == "skip40" and t != 40)
                    or (case == "first_two" and t in (10, 40))
                )
                self.assertEqual(r["action"], r["trend" if switch else "baseline"])
        for key in ["queues", "phase", "state", "baseline", "trend"]:
            self.assertEqual(
                [r[key] for r in groups["Trend"][:9]],
                [r[key] for r in groups["skip40"][:9]],
            )
        self.assertNotEqual(groups["Trend"][8]["action"], groups["skip40"][8]["action"])
