"""Reproduce one fresh training episode while preserving SUMO and signal traces."""
import argparse
from pathlib import Path
import shutil
import time

from nchu_env import GateEnv
from nchu_m4_core import train_episode
from nchu_m4_data import prepare, verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("DQN", "PPO"), default="PPO")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--resume-from", type=Path, help="Copy one model's last complete checkpoint before reproducing its next episode")
    args = parser.parse_args()
    contract = prepare(args.out)
    if args.resume_from:
        previous = verify(args.resume_from)
        if previous["contract_sha256"] != contract["contract_sha256"]:
            raise ValueError("Diagnostic resume must use the same frozen contract")
        name = f"{args.algorithm}-{args.seed}"
        shutil.copytree(args.resume_from / "models" / name, args.out / "models" / name)
    original_init, original_close = GateEnv.__init__, GateEnv.close

    def traced_init(self, *positional, **kwargs):
        kwargs["record_trace"] = True
        original_init(self, *positional, **kwargs)

    def archived_close(self):
        if getattr(self, "time", 0) >= self.horizon and hasattr(self, "directory") and self.directory.exists():
            target = args.out / "sumo_episode"
            if not target.exists():
                shutil.copytree(self.directory, target)
        original_close(self)

    GateEnv.__init__, GateEnv.close = traced_init, archived_close
    train_episode(args.out, args.algorithm, args.seed, time.monotonic()+300)
