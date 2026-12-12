"""Additional policies for the gate; leave the Phase 6 algorithms unchanged."""

import hashlib
import json
import statistics
import zipfile

import torch
from control_features import StudyEnv
from nchu_demand import ROOT
from nchu_train import CONFIG, DATA, TrainingTraffic, save_csv, schedule
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback


class DoubleDQN(DQN):
    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with torch.no_grad():
                actions = self.q_net(batch.next_observations).argmax(1, keepdim=True)
                value = self.q_net_target(batch.next_observations).gather(1, actions)
                target = batch.rewards + self.gamma * (1 - batch.dones) * value
            estimate = self.q_net(batch.observations).gather(1, batch.actions.long())
            loss = torch.nn.functional.smooth_l1_loss(estimate, target)
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            self.logger.record_mean("train/loss", loss.item())
        self._n_updates += gradient_steps


MODELS = {"DQN": DQN, "PPO": PPO, "DoubleDQN": DoubleDQN, "MaskablePPO": MaskablePPO}
RULES = ("Fixed", "Queue", "MaxPressure")


class Traffic(TrainingTraffic):
    def __init__(self, sequence, options):
        self.options = options
        super().__init__(sequence, 0)

    def make_env(self, counts):
        return StudyEnv(counts, **self.options)

    def action_masks(self):
        return self.env.action_masks()


def archived(name, seed, folder, point="final"):
    if name in ("MaskablePPO", "DoubleDQN"):
        if point not in ("final", "best"):
            raise ValueError("Only final and best study models are bundled")
        base = ROOT / "experiments/control/models"
        key = f"{name}-{seed}" + ("-best" if point == "best" else "")
        path = base / (key + ".zip")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != json.loads((base / "hashes.json").read_text())[key]
        ):
            raise ValueError("Study model hash mismatch")
        return path
    prefix = f"results/phase6/policy-{name}-core-{seed}/"
    with zipfile.ZipFile(ROOT / "submission/Source_Code.zip") as archive:
        data = archive.read(prefix + point + ".zip")
        meta = json.loads(archive.read(prefix + "run.json"))
    if point == "final" and hashlib.sha256(data).hexdigest() != meta["model_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    path = folder / f"{name}-{seed}-{point}.zip"
    path.write_bytes(data)
    return path


def decide(name, env, obs, model=None, stochastic=False):
    group = env.signal.phase // 4
    if name == "Fixed":
        return (1 - group if env.signal.elapsed >= 20 else group), None
    if name in ("Queue", "MaxPressure"):
        q = dict(zip("NESW", env.queues))
        if name == "MaxPressure":
            # Uniform turn proportions to the three non-U-turn exits.
            out = {a: env.conn.edge.getLastStepHaltingNumber(a + "_out") for a in q}
            q = {a: n - sum(out[b] for b in out if b != a) / 3 for a, n in q.items()}
        scores = [q["E"] + q["W"], q["N"] + q["S"]]
        return (1 - group if scores[1 - group] > scores[group] else group), None
    if isinstance(model, (PPO, MaskablePPO)):
        kwargs = (
            {"action_masks": env.action_masks()}
            if isinstance(model, MaskablePPO)
            else {}
        )
        with torch.no_grad():
            dist = model.policy.get_distribution(
                model.policy.obs_to_tensor(obs)[0], **kwargs
            )
            probs = dist.distribution.probs[0].tolist()
            return int(dist.get_actions(deterministic=not stochastic).item()), probs
    return int(model.predict(obs, deterministic=True)[0]), None


def validate(name, model, conf, options):
    rows = []
    for scenario in conf["scenarios"]:
        for seed in conf["validation_traffic_seeds"]:
            env = StudyEnv(DATA / scenario, **options)
            try:
                obs, _ = env.reset(seed=seed)
                while True:
                    action, _ = decide(name, env, obs, model)
                    obs, _, term, trunc, metrics = env.step(action)
                    if term or trunc:
                        rows.append(dict(scenario=scenario, **metrics))
                        break
            finally:
                env.close()
    return rows


class Selection(BaseCallback):
    def __init__(self, name, folder, config, traffic, emit):
        super().__init__()
        self.name, self.folder, self.config = name, folder, config
        self.traffic, self.emit = traffic, emit
        self.best, self.seen, self.rows = None, 0, []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # Evaluate after the preceding rollout's optimizer steps.
        ep = len(self.traffic.history)
        if ep > self.seen:
            self.seen = ep
            save_csv(self.folder / "training.csv", self.traffic.history)
            self.emit(episode=ep, reward=self.traffic.history[-1]["training_return"])
            if ep % 5 == 0:
                self.check(ep)

    def check(self, ep):
        self.model.save(self.folder / f"checkpoint_{ep:03}.zip")
        rows = validate(self.name, self.model, self.config, self.traffic.options)
        self.rows.extend(dict(episode=ep, **r) for r in rows)
        save_csv(self.folder / "validation.csv", self.rows)
        score = (
            sum(r["unfinished_vehicles"] + r["unfinished_pedestrians"] for r in rows),
            sum(r["vehicle_teleports"] + r["collisions"] for r in rows),
            statistics.mean(r["mean_total_queue"] for r in rows),
        )
        if self.best is None or score < self.best:
            self.best = score
            self.model.save(self.folder / "best.zip")
            (self.folder / "selection.json").write_text(
                json.dumps({"episode": ep, "score": score})
            )
        self.emit(validation=ep, score=score)


def train(name, seed, episodes, folder, emit, options=None):
    conf = json.loads(CONFIG.read_text())
    traffic = Traffic(schedule(conf, seed, episodes), options or {})
    try:
        model = MODELS[name](
            "MlpPolicy",
            traffic,
            device="cpu",
            seed=seed,
            policy_kwargs={"net_arch": [64, 64]},
            **conf["PPO" if "PPO" in name else "DQN"],
        )
        cb = Selection(name, folder, conf, traffic, emit)
        model.learn(episodes * (traffic.horizon // 5), callback=cb)
        model.save(folder / "final.zip")
        save_csv(folder / "training.csv", traffic.history)
        emit(episode=episodes, reward=traffic.history[-1]["training_return"])
        cb.check(episodes)
    finally:
        traffic.close()
