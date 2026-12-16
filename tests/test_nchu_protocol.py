"""M6 guards prevent silently unequal budgets, data leakage and incompatible resume."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nchu_demand import ROOT
from nchu_protocol import checked_budget, check_runtime, protocol, schedule, validate_config


def config():
    return {**json.loads((ROOT / "configs/m4.json").read_text(encoding="utf-8")), "device": "cpu"}


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Optional M4 training dependencies not installed")
class ProtocolTests(unittest.TestCase):
    def test_budget_pairing_and_independent_seed_partitions(self):
        conf = config()
        frozen = protocol(conf)
        self.assertEqual(frozen["budget"]["decisions_per_model"], 16200)
        self.assertEqual(frozen["budget"]["total_formal_decisions"], 97200)
        self.assertEqual(frozen["final_test"]["rl_cases"], 720)
        self.assertEqual(frozen["final_test"]["baseline_cases"], 360)
        self.assertEqual(len(frozen["observation"]["names"]), 65)
        self.assertEqual(frozen["scenario_episodes_per_model"], {"offpeak": 10, "morning": 10, "evening": 10})
        # Check the real training helper, not only manifest arithmetic.
        from nchu_m4_core import schedule as training_schedule
        seen = set()
        for seed in conf["training_seeds"]:
            rows = frozen["training_schedule_shared_by_algorithms"][str(seed)]
            self.assertEqual([(r["scenario"], r["traffic_seed"]) for r in rows], training_schedule(conf, seed, 30)[:30])
            seeds = {r["traffic_seed"] for r in rows}
            self.assertFalse(seen & seeds)
            seen.update(seeds)
        self.assertFalse(seen & set(conf["validation_traffic_seeds"] + conf["test_traffic_seeds"]))

    def test_reject_unimplemented_timing_leakage_and_rollout_overshoot(self):
        original = config()
        edits = ({"decision_interval_s": 10}, {"horizon_s": 2800}, {"episodes": 31},
                 {"reward_profile": "fair_wait"}, {"train_scenarios": []},
                 {"test_traffic_seeds": [101, 2001]}, {"validation_checkpoints": [15, 31]},
                 {"PPO": {**original["PPO"], "n_steps": 256}},
                 {"DQN": {**original["DQN"], "train_freq": 16}})
        for editspec in edits:
            with self.subTest(edit=editspec), self.assertRaises(ValueError):
                validate_config({**original, **editspec})
        for minutes in (0, -1, 61, float("inf"), float("nan")):
            with self.subTest(minutes=minutes), self.assertRaises(ValueError):
                checked_budget(minutes)
        self.assertEqual(checked_budget(60), 3600)

    def test_runtime_drift_rejected_for_new_and_resumed_studies(self):
        from nchu_protocol import runtime_snapshot
        conf, current = config(), runtime_snapshot()
        check_runtime(conf, current, copy.deepcopy(current))
        for kind, key in (("binaries", "sumo"), ("packages", "torch"), ("packages", "traci")):
            changed = copy.deepcopy(current)
            changed[kind][key] = "0.0.0"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Runtime"):
                check_runtime(conf, changed, current)
        changed = {**current, "python": "3.11.0"}
        with self.assertRaisesRegex(ValueError, "Runtime differs"):
            check_runtime(conf, changed, current)

    def test_prepared_bundle_audits_and_rejects_protocol_and_input_changes(self):
        from nchu_m4_data import prepare, verify, verify_runtime
        from nchu_m6_audit import audit
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "study"
            contract = prepare(root)
            # No policy construction/learning is allowed during this audit.
            with patch("nchu_m4_core.ALGORITHMS", {}):
                report = audit(root)
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["formal_training_started"])
            self.assertFalse((root / "models").exists())
            self.assertEqual(report["scenarios"]["evening"]["demand_totals"],
                             {"car": 213, "motorcycle": 165, "pedestrian": 112})
            self.assertEqual(verify_runtime(root), report["runtime"])
            with patch("nchu_m4_data.runtime_snapshot", return_value={**report["runtime"], "python": "0"}):
                with self.assertRaisesRegex(ValueError, "Runtime differs"):
                    verify_runtime(root)
            path = root / "protocol.json"
            original = path.read_bytes()
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Frozen protocol/runtime changed"):
                verify(root)
            path.write_bytes(original)
            self.assertEqual(verify(root)["contract_sha256"], contract["contract_sha256"])


if __name__ == "__main__":
    unittest.main()
