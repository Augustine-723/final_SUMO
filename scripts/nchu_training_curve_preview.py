"""Plot the archived Phase 6 core reward curves on shared axes."""
import argparse
import csv
from io import TextIOWrapper
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(archive, output):
    fig, panels = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    with ZipFile(archive) as source:
        for ax, method, color in zip(panels, ("DQN", "PPO"), ("#216391", "#a64921")):
            runs = []
            for seed in (11, 22, 33):
                path = f"results/phase6/policy-{method}-core-{seed}/training.csv"
                with TextIOWrapper(source.open(path), encoding="utf-8", newline="") as stream:
                    rewards = [float(row["episode_reward"]) for row in csv.DictReader(stream)]
                if len(rewards) != 30:
                    raise ValueError(f"Expected 30 training episodes: {path}")
                runs.append(rewards)
                ax.plot(range(1, 31), rewards, color=color, alpha=.29, lw=1,
                        label="Each training seed" if seed == 11 else None)
            trend = [mean(rewards[episode] for rewards in runs
                          for episode in range(start, start + 3))
                     for start in range(0, 30, 3)]
            ax.plot(range(3, 31, 3), trend, marker="o", ms=4, lw=2.4, color=color,
                    label="3-episode blocks, averaged across seeds")
            ax.set(title=method, xlabel="Training episode", xlim=(1, 30),
                   xticks=[1, 5, 10, 15, 20, 25, 30])
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower right", frameon=True, fontsize=8)
    panels[0].set_ylabel("Episode queue reward")
    fig.suptitle("Traffic signal training at the NCHU main gate", fontsize=15, weight="bold")
    fig.text(.5, .025, "Higher reward means less cumulative queueing. Training seeds 11, 22 and 33.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .92))
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    plot(args.archive, args.output)
