"""Training plumbing tests; real policies learn only on an eight-step toy task."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class Toy(gym.Env):
    action_space = gym.spaces.Discrete(2)
    observation_space = gym.spaces.Box(0, 1, (3,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        obs = np.array([self.t/8, float(action), 1.0], dtype=np.float32)
        return obs, float(action == self.t % 2), self.t == 8, False, {}


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Optional M4 training dependencies not installed")
class M4Tests(unittest.TestCase):
    def test_failure_capture_preserves_model_free_replay_after_temp_cleanup(self):
        import json
        import shutil
        import time
        from types import SimpleNamespace
        from nchu_m4_core import archive_failure, Traffic
        from nchu_quality import QUALITY_FIELDS
        from nchu_m4_data import sha
        fixture=Path(__file__).resolve().parents[1]/'data/nchu/regressions/dqn11-evening-1110003'
        with TemporaryDirectory() as temporary:
            base=Path(temporary)
            inputs=base/'model/inputs'
            shutil.copytree(fixture,inputs/'data/evening')
            episode=base/'sumo-temp'
            episode.mkdir()
            shutil.copy2(fixture/'reference.rou.xml',episode/'gate.rou.xml')
            (episode/'sumo.log').write_text('one jam warning')
            requests=json.loads((fixture/'actions.json').read_text())['actions']
            relative=archive_failure(inputs,episode,'evening',1110003,4,requests,{'seconds':2700,'jammed_pedestrians':1})
            shutil.rmtree(episode)
            out=inputs.parent/relative
            record=json.loads((out/'actions.json').read_text())
            self.assertEqual(record['actions'],requests)
            self.assertEqual(record['traffic_seed'],1110003)
            self.assertTrue(all(sha(out/name)==digest for name,digest in record['input_sha256'].items()))
            self.assertEqual(sha(out/'reference.rou.xml'),sha(fixture/'reference.rou.xml'))
            self.assertEqual((out/'sumo.log').read_text(),'one jam warning')
            # Exercise the wrapper hook before a VecEnv can auto-reset/clean it.
            episode.mkdir()
            shutil.copy2(fixture/'reference.rou.xml',episode/'gate.rou.xml')
            info={**{field:0 for field in QUALITY_FIELDS},'seconds':2700,'jammed_pedestrians':1}
            traffic=object.__new__(Traffic)
            traffic.root,traffic.scenario,traffic.traffic_seed=inputs,'evening',1110003
            traffic.completed,traffic.history,traffic.requests,traffic.started=3,[],requests[:-1],time.monotonic()
            traffic.env=SimpleNamespace(directory=episode,step=lambda action:(np.zeros(65),-1,False,True,info))
            _,_,terminated,truncated,result=traffic.step(requests[-1])
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(traffic.completed,4)
            self.assertEqual(traffic.history[0]['episode'],4)
            captured=inputs.parent/result['failure_evidence']
            self.assertEqual(json.loads((captured/'actions.json').read_text())['actions'],requests)

    def test_episode_checkpoint_resume_preserves_dqn_and_ppo_updates(self):
        import torch
        from nchu_m4_core import ALGORITHMS, load_checkpoint, save_checkpoint
        torch.set_num_threads(1)
        for algorithm in ("DQN", "PPO"):
            with self.subTest(algorithm=algorithm), TemporaryDirectory() as temporary:
                kwargs = {"learning_starts": 0, "buffer_size": 100, "train_freq": 4,
                          "batch_size": 4, "target_update_interval": 8} if algorithm == "DQN" else {
                              "n_steps": 4, "batch_size": 4, "n_epochs": 1}
                model = ALGORITHMS[algorithm]("MlpPolicy", Toy(), seed=11, device="cpu",
                                               policy_kwargs={"net_arch": [8]}, **kwargs)
                model.m4_total_timesteps = 16
                model.learn(8, reset_num_timesteps=False)
                folder = Path(temporary) / "checkpoint"
                save_checkpoint(folder, model, {"algorithm": algorithm})
                model.learn(8, reset_num_timesteps=False)
                weights = {k: v.clone() for k, v in model.policy.state_dict().items()}
                resumed, _ = load_checkpoint(folder, algorithm, Toy())
                resumed.learn(8, reset_num_timesteps=False)
                self.assertEqual(resumed.num_timesteps, 16)
                self.assertEqual(resumed._n_updates, model._n_updates)
                self.assertEqual(resumed._current_progress_remaining, 0)
                for key, tensor in weights.items():
                    self.assertTrue(torch.equal(tensor, resumed.policy.state_dict()[key]), key)
                if algorithm == "DQN":
                    self.assertEqual(resumed.replay_buffer.size(), model.replay_buffer.size())
                model.get_env().close()
                resumed.get_env().close()

    def test_portable_inputs_and_contract_tamper_detection(self):
        import json
        from nchu_demand import load_counts, load_directions
        from nchu_m4_data import prepare, verify, environment_options
        from nchu_signal_plan import SignalPlan
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "study"
            contract = prepare(root)
            self.assertEqual(len(contract["scenarios"]), 6)
            for scenario in contract["scenarios"]:
                counts, options = environment_options(root, scenario)
                bins = load_counts(counts)
                self.assertEqual(len(bins), 2)
                self.assertEqual(len(load_directions(options["pedestrian_directions"], bins)), 8)
                self.assertEqual(SignalPlan.load(options["pedestrian_plan"]).document["duration_s"], 2700)
            moved = Path(temporary) / "moved"
            root.rename(moved)
            self.assertEqual(verify(moved)["contract_sha256"], contract["contract_sha256"])
            path = moved / "data/offpeak/counts.csv"
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Frozen input changed"):
                verify(moved)


if __name__ == "__main__":
    unittest.main()
