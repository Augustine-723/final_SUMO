"""Guard paired uncertainty against treating individual trips as independent runs."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nchu_m4_results import paired_bootstrap, report


class PairedUncertaintyTests(unittest.TestCase):
    def test_common_traffic_noise_cancels_for_constant_difference(self):
        traffic = np.array([[0, 100, 1000, 9]], dtype=float)
        result = paired_bootstrap(np.repeat(traffic+3, 3, axis=0), traffic)
        self.assertEqual(result, {"difference": 3.0, "ci95_low": 3.0, "ci95_high": 3.0})

    def test_model_seed_variability_is_retained(self):
        result = paired_bootstrap([[0, 0], [10, 10], [20, 20]], [[0, 0]])
        self.assertEqual(result["difference"], 10)
        self.assertLess(result["ci95_low"], 10)
        self.assertGreater(result["ci95_high"], 10)

    def test_unpaired_or_insufficient_traffic_is_rejected(self):
        for left, right in (([[1]], [[1]]), ([[1, 2]], [[1, 2, 3]])):
            with self.assertRaises(ValueError):
                paired_bootstrap(left, right)

    def test_partial_or_invalid_results_cannot_publish_intervals(self):
        from nchu_m4_data import atomic_json
        config = {"training_seeds": [11], "algorithms": ["DQN", "PPO"],
                  "test_scenarios": ["offpeak"], "test_traffic_seeds": [2001, 2002]}
        result = {"contract_sha256": "test", "scenario": "offpeak", "traffic_seed": 2001,
                  "valid": False, "algorithm": "DQN", "model_seed": 11,
                  "route_sha256": "same", "seconds": 2700, "pedestrian_plan_sha256": "plan",
                  "effective_vehicle_wait": {"mean_s": 1, "p95_s": 2, "max_s": 3},
                  "roadside_pedestrian_wait": {"mean_s": 1, "p95_s": 2, "max_s": 3},
                  "effective_vehicle_wait_by_origin": {"P": {"mean_s": 1}}, "max_queue_by_arm": {"P": 1}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "test/DQN-11/30/offpeak/2001"
            case.mkdir(parents=True)
            atomic_json(case / "result.json", result)
            out = root / "report"
            out.mkdir()
            (out / "comparisons.csv").write_text("old intervals")
            with patch("nchu_m4_results.verify", return_value={"config": config, "contract_sha256": "test"}):
                summary = report(root, out)
            self.assertFalse(summary["formal_test_complete_and_valid"])
            self.assertEqual(summary["invalid_final_cases"], 1)
            self.assertEqual(summary["expected_final_test_cases"], 10)
            self.assertEqual(json.loads((out / "comparisons.json").read_text()), [])
            self.assertFalse((out / "comparisons.csv").exists())
            # A second method using different traffic must be rejected, not paired.
            result.update(algorithm="PPO", route_sha256="different")
            case = root / "test/PPO-11/30/offpeak/2001"
            case.mkdir(parents=True)
            atomic_json(case / "result.json", result)
            with patch("nchu_m4_results.verify", return_value={"config": config, "contract_sha256": "test"}):
                with self.assertRaisesRegex(ValueError, "Unpaired"):
                    report(root, out)

    def test_complete_grid_publishes_known_paired_differences(self):
        from nchu_m4_data import atomic_json
        config = {"training_seeds": [11], "algorithms": ["DQN", "PPO"],
                  "test_scenarios": ["offpeak"], "test_traffic_seeds": [2001, 2002]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method, value in (("DQN", 10), ("PPO", 12), ("replay", 14), ("fixed", 14), ("actuated", 14)):
                for seed in config["test_traffic_seeds"]:
                    result = {"contract_sha256": "test", "scenario": "offpeak", "traffic_seed": seed,
                              "valid": True, "route_sha256": str(seed), "seconds": 2700,
                              "pedestrian_plan_sha256": "plan", "episode_reward": -value,
                              "effective_vehicle_wait": dict(mean_s=value, p95_s=value, max_s=value),
                              "roadside_pedestrian_wait": dict(mean_s=value, p95_s=value, max_s=value),
                              "effective_vehicle_wait_by_origin": {"P": {"mean_s": value}}, "max_queue_by_arm": {"P": 1}}
                    if method in config["algorithms"]:
                        result.update(algorithm=method, model_seed=11)
                        folder = root / "test" / method / str(seed)
                    else:
                        result["controller_name"] = method
                        folder = root / "baselines" / method / str(seed)
                    folder.mkdir(parents=True)
                    atomic_json(folder / "result.json", result)
            with patch("nchu_m4_results.verify", return_value={"config": config, "contract_sha256": "test"}):
                summary = report(root, root / "report")
            self.assertTrue(summary["formal_test_complete_and_valid"])
            self.assertEqual(summary["comparisons"], 49)
            comparisons = json.loads((root / "report/comparisons.json").read_text())
            row = next(r for r in comparisons if r["left"] == "DQN" and r["right"] == "PPO" and r["metric"] == "vehicle_wait_mean_s")
            self.assertEqual((row["difference"], row["ci95_low"], row["ci95_high"]), (-2, -2, -2))


if __name__ == "__main__":
    unittest.main()
