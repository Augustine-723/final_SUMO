import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nchu_checkpoint_learning import load_protocol, training_config, training_schedule
from nchu_train import schedule as phase6_schedule


class CheckpointLearningProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.phase6, cls.phase7 = load_protocol()

    def test_schedule_matches_phase6_and_pairs_algorithms(self):
        for seed in self.protocol["training"]["training_seeds"]:
            expected = phase6_schedule(self.phase6, seed, 150)
            actual_dqn = training_schedule(self.phase6, seed, 150)
            actual_ppo = training_schedule(self.phase6, seed, 150)
            self.assertEqual(actual_dqn, expected)
            self.assertEqual(actual_ppo, expected)
            self.assertEqual(len(actual_dqn), 153)

    def test_dqn_epsilon_decay_keeps_original_absolute_step_budget(self):
        config = training_config("DQN", self.phase6, self.protocol, 150)
        decay_steps = round(
            config["exploration_fraction"]
            * self.protocol["training"]["decisions_per_model"]
        )
        self.assertEqual(decay_steps, 8910)
        self.assertEqual(config["exploration_final_eps"], 0.05)

    def test_checkpoint_zero_is_before_learning(self):
        boundaries = self.protocol["training"]["checkpoint_episodes"]
        self.assertEqual(boundaries[0], 0)
        self.assertEqual(boundaries[-1], 150)

    def test_final_phase7_seeds_are_fresh_and_disjoint(self):
        final_seeds = set(
            self.protocol["final_phase7_comparison"]["traffic_seeds"]
        )
        phase7_seeds = set(range(
            self.phase7["traffic_seed_first"],
            self.phase7["traffic_seed_first"]
            + self.phase7["traffic_seed_count"],
        ))
        self.assertEqual(len(final_seeds), 20)
        self.assertTrue(final_seeds.isdisjoint(phase7_seeds))


if __name__ == "__main__":
    unittest.main()
