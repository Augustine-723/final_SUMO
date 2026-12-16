"""Episode-boundary training checkpoints with fixed whole-study schedules."""
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import shutil
import time
from uuid import uuid4
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from nchu_env import GateEnv
from nchu_quality import quality_errors
from nchu_m4_data import atomic_json, environment_options, sha, verify, verify_runtime
from nchu_protocol import schedule


class FixedBudgetProgress:
    def _update_current_progress_remaining(self, num_timesteps, total_timesteps):
        # Calling learn once per episode must not restart DQN's epsilon decay.
        target = getattr(self, "m4_total_timesteps", total_timesteps)
        self._current_progress_remaining = max(0.0, 1.0 - num_timesteps / target)


class M4DQN(FixedBudgetProgress, DQN):
    pass


class M4PPO(FixedBudgetProgress, PPO):
    pass


ALGORITHMS = {"DQN": M4DQN, "PPO": M4PPO}


class Traffic(gym.Env):
    def __init__(self, root, config, model_seed, completed=0, target_episodes=None):
        super().__init__()
        self.root, self.config, self.completed = Path(root), config, completed
        self.sequence = schedule(config, model_seed, target_episodes or config["episodes"])
        self.env = None
        counts, options = environment_options(root, self.sequence[completed][0])
        example = GateEnv(counts, **options)
        self.action_space, self.observation_space = example.action_space, example.observation_space
        self.history = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.env:
            self.env.close()
        self.scenario, self.traffic_seed = self.sequence[self.completed]
        self.requests = []
        counts, kwargs = environment_options(self.root, self.scenario)
        self.env = GateEnv(counts, **kwargs)
        self.started = time.monotonic()
        observation, info = self.env.reset(seed=self.traffic_seed)
        return observation, info

    def step(self, action):
        self.requests.append(int(action))
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        done = terminated or truncated
        if done:
            if not quality(info):
                info['failure_evidence'] = archive_failure(self.root, self.env.directory,
                    self.scenario, self.traffic_seed, self.completed + 1, self.requests, info)
            self.completed += 1
            self.history.append({"episode": self.completed, "scenario": self.scenario,
                                 "traffic_seed": self.traffic_seed, "wall_s": time.monotonic()-self.started, **info})
        # This study is a finite horizon task (time is in the observation).
        return obs, reward, done, False, info

    def close(self):
        if self.env:
            self.env.close()


class Deadline(BaseCallback):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline
        self.expired = False

    def _on_step(self):
        self.expired = time.monotonic() >= self.deadline
        return not self.expired


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(folder, model, metadata):
    """Publish a checkpoint only after model, replay buffer and RNG all exist."""
    folder = Path(folder)
    if folder.exists():
        raise ValueError("Checkpoint already exists")
    stage = folder.with_name(folder.name + ".writing-" + uuid4().hex[:8])
    stage.mkdir(parents=True, exist_ok=False)
    model.save(stage / "model.zip")
    if isinstance(model, DQN):
        model.save_replay_buffer(stage / "replay.pkl")
    with (stage / "rng.pkl").open("wb") as stream:
        pickle.dump(rng_state(), stream)
    metadata = {**metadata, "num_timesteps": model.num_timesteps,
                "gradient_updates": model._n_updates,
                "artifact_sha256": {p.name: sha(p) for p in stage.iterdir()}}
    atomic_json(stage / "metadata.json", metadata)
    stage.rename(folder)
    return metadata


def load_checkpoint(folder, algorithm, env=None, device="cpu"):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta["algorithm"] != algorithm:
        raise ValueError("Checkpoint algorithm differs from the requested loader")
    for name, expected in meta["artifact_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Checkpoint artifact changed: {name}")
    model = ALGORITHMS[algorithm].load(folder / "model.zip", env=env, device=device, force_reset=True)
    if isinstance(model, DQN) and env is not None:
        model.load_replay_buffer(folder / "replay.pkl")
    if env is not None:
        # Only load RNG from our own hash-checked local checkpoint bundle.
        with (folder / "rng.pkl").open("rb") as stream:
            restore_rng(pickle.load(stream))
    return model, meta


def quality(info):
    return not quality_errors(info)


def archive_failure(inputs, directory, scenario, seed, episode, requests, info):
    """Save a model-free replay before SB3 resets/cleans the finished environment."""
    inputs, directory = Path(inputs), Path(directory)
    relative = Path('failures') / f'episode_{episode:04}_{uuid4().hex[:8]}'
    out = inputs.parent / relative
    out.mkdir(parents=True, exist_ok=False)
    for name in ('counts.csv', 'pedestrian_directions.json', 'signal_plan.json'):
        shutil.copy2(inputs / 'data' / scenario / name, out / name)
    for name in ('gate.net.xml', 'gate.rou.xml', 'sumo.log', 'trips.xml', 'stats.xml'):
        if (directory / name).exists():
            shutil.copy2(directory / name, out / name)
    shutil.copy2(directory / 'gate.rou.xml', out / 'reference.rou.xml')
    atomic_json(out / 'actions.json', {'traffic_seed': seed, 'horizon_s': info['seconds'],
        'decision_interval_s': 5, 'actions': list(requests),
        'source': 'automatic quality-failure capture; synthetic M7 study',
        'input_sha256': {name: sha(out / name) for name in ('counts.csv', 'pedestrian_directions.json', 'signal_plan.json')}})
    atomic_json(out / 'summary.json', info)
    return relative.as_posix()


def train_episode(root, algorithm, model_seed, deadline, *, pilot=False):
    root = Path(root)
    contract = verify(root)
    verify_runtime(root, contract)
    conf = contract["config"]
    torch.set_num_threads(conf["torch_threads"])
    device = conf.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA PyTorch is unavailable. See requirements-m4-gpu.txt; CPU is not silently substituted.")
    base = root / ("pilots" if pilot else "models") / f"{algorithm}-{model_seed}"
    base.mkdir(parents=True, exist_ok=True)
    state_path = base / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "algorithm": algorithm, "model_seed": model_seed, "contract_sha256": contract["contract_sha256"],
        "completed_episodes": 0, "history": [], "device": device, "pilot": pilot}
    if state["contract_sha256"] != contract["contract_sha256"] or state["device"] != device:
        raise ValueError("Resume contract/device differs from the saved experiment")
    # Recover a fully published checkpoint if interruption happened before the
    # small state pointer was updated. Incomplete *.writing-* folders are ignored.
    orphan_name = f"checkpoints/episode_{state['completed_episodes']+1:04}"
    orphan = base / orphan_name
    if orphan.exists():
        recovered, metadata = load_checkpoint(orphan, algorithm, device=device)
        if metadata["contract_sha256"] != contract["contract_sha256"]:
            raise ValueError("Orphan checkpoint belongs to a different experiment")
        state["history"].append(metadata["episode_record"])
        state.update(completed_episodes=metadata["episode"], checkpoint=orphan_name, status="checkpoint_recovered")
        atomic_json(state_path, state)
        return state
    target = conf["pilot_episodes"] if pilot else conf["episodes"]
    if state["completed_episodes"] >= target:
        return state
    if time.monotonic() >= deadline:
        return state
    # Every model carries portable relative inputs, independent of temp paths.
    inputs = base / "inputs"
    if not inputs.exists():
        shutil.copytree(root / "data", inputs / "data")
        shutil.copy2(root / "experiment.json", inputs / "experiment.json")
        for file in ("protocol.json", "runtime.json"):
            shutil.copy2(root / file, inputs / file)
    verify(inputs)
    completed = state["completed_episodes"]
    env = Traffic(inputs, conf, model_seed, completed, target)
    decisions = conf["horizon_s"] // conf["decision_interval_s"]
    start = time.monotonic()
    try:
        if state.get("checkpoint"):
            model, _ = load_checkpoint(base / state["checkpoint"], algorithm, env, device)
        else:
            model = ALGORITHMS[algorithm]("MlpPolicy", env, seed=model_seed, device=device,
                    policy_kwargs={"net_arch": conf["hidden_layers"]}, **conf[algorithm])
            model.m4_total_timesteps = target * decisions
        if model.num_timesteps != completed * decisions:
            raise ValueError("Checkpoint budget does not match completed episodes")
        budget = Deadline(deadline)
        model.learn(total_timesteps=decisions, reset_num_timesteps=False, callback=budget)
        if budget.expired or model.num_timesteps != (completed + 1) * decisions or len(env.history) != 1:
            state.update(status="paused_at_previous_episode", discarded_partial_decisions=model.num_timesteps-completed*decisions)
            atomic_json(state_path, state)
            return state
        if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
            raise RuntimeError("Nonfinite policy parameters")
        if model._n_updates < 1:
            raise RuntimeError("Pilot/training produced no gradient updates")
        record = env.history[0]
        if not quality(record):
            failed_file = f"failed_episode_{completed+1:04}.json"
            atomic_json(base / failed_file, record)
            state.update(status="failed_quality_check", failed_episode=failed_file)
            atomic_json(state_path, state)
            raise RuntimeError(f"Unsafe or incomplete training episode: {algorithm}/{model_seed}")
        checkpoint = f"checkpoints/episode_{completed+1:04}"
        meta = {"algorithm": algorithm, "model_seed": model_seed, "episode": completed+1,
                "protocol_version": conf["protocol_version"],
                "target_episodes": target, "contract_sha256": contract["contract_sha256"],
                "device": device, "observation_version": conf["observation_version"],
                "observation_size": 65, "reward_profile": conf["reward_profile"],
                "terminal_semantics": conf["terminal_semantics"],
                "episode_record": record,
                "hyperparameters": conf[algorithm],
                "versions": {p: version(p) for p in ("torch", "stable-baselines3", "gymnasium", "numpy")}}
        save_checkpoint(base / checkpoint, model, meta)
        # Verify serialization does not change inference (no new simulation).
        restored, _ = load_checkpoint(base / checkpoint, algorithm, device=device)
        probe = np.zeros((65,), dtype=np.float32)
        if not np.array_equal(model.predict(probe, deterministic=True)[0], restored.predict(probe, deterministic=True)[0]):
            raise RuntimeError("Restored checkpoint action differs")
        for key, tensor in model.policy.state_dict().items():
            if not torch.equal(tensor, restored.policy.state_dict()[key]):
                raise RuntimeError(f"Restored parameter differs: {key}")
        state["history"].append(record)
        state.update(completed_episodes=completed+1, checkpoint=checkpoint,
                     status="training_complete_pending_validation" if completed+1 == target else "checkpointed",
                     last_episode_wall_s=time.monotonic()-start, discarded_partial_decisions=0)
        atomic_json(state_path, state)
        print(json.dumps({"algorithm": algorithm, "seed": model_seed, "pilot": pilot,
                          "episodes": f"{completed+1}/{target}", "steps": model.num_timesteps,
                          "wall_s": round(time.monotonic()-start, 2), "checkpoint": str(base / checkpoint)}), flush=True)
        return state
    finally:
        env.close()


def evaluate_episode(root, checkpoint, algorithm, scenario, traffic_seed, out, deadline):
    out = Path(out)
    contract = verify(root)
    verify_runtime(root, contract)
    if (out / "result.json").exists():
        result = json.loads((out / "result.json").read_text())
        if (result["checkpoint_sha256"] != sha(Path(checkpoint) / "model.zip") or result["scenario"] != scenario
                or result["traffic_seed"] != traffic_seed or result["contract_sha256"] != contract["contract_sha256"]):
            raise ValueError("Existing evaluation result does not match this request")
        return result
    if time.monotonic() >= deadline:
        return None
    model, metadata = load_checkpoint(checkpoint, algorithm)
    if metadata["contract_sha256"] != contract["contract_sha256"]:
        raise ValueError("Checkpoint and evaluation experiment differ")
    counts, options = environment_options(root, scenario)
    env = GateEnv(counts, **options)
    try:
        observation, start = env.reset(seed=traffic_seed)
        while time.monotonic() < deadline:
            action = int(model.predict(observation, deterministic=True)[0])
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                result = {"scenario": scenario, "traffic_seed": traffic_seed, "checkpoint_sha256": sha(Path(checkpoint)/"model.zip"),
                          "algorithm": algorithm, "model_seed": metadata["model_seed"],
                          "contract_sha256": metadata["contract_sha256"], "valid": quality(info), **info}
                out.mkdir(parents=True, exist_ok=True)
                atomic_json(out / "result.json", result)
                return result
        return None
    finally:
        env.close()
