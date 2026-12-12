"""Additional tests for requirements-control.txt."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class ControlTests(unittest.TestCase):
    def test_mask_bounds(self):
        from nchu_env import GateEnv

        for phase, elapsed, expected in [
            (0, 5, [1, 0]),
            (0, 6, [1, 1]),
            (4, 10, [1, 1]),
            (4, 45, [1, 0]),
            (0, 45, [0, 1]),
            (7, 2, [0, 1]),
        ]:
            env = SimpleNamespace(signal=SimpleNamespace(phase=phase, elapsed=elapsed))
            self.assertEqual(GateEnv.action_masks(env).tolist(), expected)

    def test_downstream_pressure(self):
        if find_spec("sb3_contrib") is None:
            self.skipTest("Install requirements-control.txt")
        from control_models import decide

        edge = SimpleNamespace(
            getLastStepHaltingNumber=lambda arm: 15 if arm == "E_out" else 0
        )
        env = SimpleNamespace(
            signal=SimpleNamespace(phase=0, elapsed=12),
            conn=SimpleNamespace(edge=edge),
            queues=[5, 4, 5, 4],
        )
        self.assertEqual(decide("Queue", env, None)[0], 1)
        self.assertEqual(decide("MaxPressure", env, None)[0], 0)

    def test_reject_incompatible_geometry(self):
        from tempfile import TemporaryDirectory

        from nchu_scenario import network

        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "shape.csv"
            file.write_text("arm,latitude,longitude\nN,24,120\nN,23.99,120\n")
            with self.assertRaises(ValueError):
                network(Path(tmp), file)
