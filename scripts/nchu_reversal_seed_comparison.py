#!/usr/bin/env python3
"""Summarize selected Phase 7 reversal traces without running SUMO."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/phase7/reversal_recovery"
TRACE_PATH = RESULTS / "trace.csv"
EPISODES_PATH = RESULTS / "episodes.csv"
COMPARISON_PATH = RESULTS / "selected_seeds_comparison.csv"
FIGURE_PATH = RESULTS / "selected_seeds_queues_phases.png"
FINDINGS_PATH = RESULTS / "selected_seeds_findings.md"

TRAFFIC_SEEDS = ("701", "707", "718")
POLICIES = (
    ("DQN", "11", "DQN seed 11", "#0072B2"),
    ("DQN", "22", "DQN seed 22", "#E69F00"),
    ("actuated", "", "Queue-actuated", "#009E73"),
)
PHASE_COLORS = {
    "NS_green": "#009E73",
    "EW_green": "#0072B2",
    "clearance": "#E69F00",
    "yellow": "#D55E00",
    "all_red": "#555555",
}
SWITCH_TIME = 900
WINDOW_START = 600
WINDOW_END = 1350
SAMPLE_SECONDS = 5


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def phase_group(phase):
    if phase in ("NS_green", "EW_green"):
        return phase
    for suffix in ("clearance", "yellow", "all_red"):
        if phase.endswith(suffix):
            return suffix
    raise ValueError(f"Unexpected phase label: {phase}")


def main():
    trace = read_csv(TRACE_PATH)
    episodes = read_csv(EPISODES_PATH)
    trace_by_run = {}
    episode_by_run = {}

    for row in trace:
        key = (row["traffic_seed"], row["policy"], row["model_seed"])
        if row["traffic_seed"] in TRAFFIC_SEEDS:
            if key in trace_by_run:
                trace_by_run[key].append(row)
            else:
                trace_by_run[key] = [row]

    for row in episodes:
        key = (row["traffic_seed"], row["policy"], row["model_seed"])
        if row["traffic_seed"] in TRAFFIC_SEEDS:
            if key in episode_by_run:
                raise ValueError(f"Duplicate episode row for {key}")
            episode_by_run[key] = row

    expected_keys = {
        (seed, policy, model_seed)
        for seed in TRAFFIC_SEEDS
        for policy, model_seed, _, _ in POLICIES
    }
    if not expected_keys <= set(trace_by_run) or not expected_keys <= set(episode_by_run):
        raise ValueError("Selected traffic seeds do not contain all requested runs")

    comparison = []
    selected_trace = {}
    for seed in TRAFFIC_SEEDS:
        for policy, model_seed, label, _ in POLICIES:
            key = (seed, policy, model_seed)
            rows = sorted(trace_by_run[key], key=lambda row: int(row["time_s"]))
            by_time = {int(row["time_s"]): row for row in rows}
            if len(by_time) != len(rows):
                raise ValueError(f"Duplicate trace timestamp for {key}")

            window_rows = [
                row for row in rows
                if WINDOW_START <= int(row["time_s"]) <= WINDOW_END
            ]
            expected_times = list(range(WINDOW_START, WINDOW_END + 1, SAMPLE_SECONDS))
            if [int(row["time_s"]) for row in window_rows] != expected_times:
                raise ValueError(f"Missing or irregular samples in plotted window for {key}")
            post_switch_rows = [
                row for row in window_rows
                if SWITCH_TIME <= int(row["time_s"]) <= WINDOW_END
            ]
            switch_row = by_time.get(SWITCH_TIME)
            if switch_row is None:
                raise ValueError(f"Missing t={SWITCH_TIME} trace sample for {key}")

            longest_gap_samples = 0
            current_gap_samples = 0
            for row in post_switch_rows:
                if row["signal_phase"] == "NS_green":
                    longest_gap_samples = max(longest_gap_samples, current_gap_samples)
                    current_gap_samples = 0
                else:
                    current_gap_samples += 1
            longest_gap_samples = max(longest_gap_samples, current_gap_samples)

            above_threshold_excursions = 0
            was_above_threshold = False
            for row in post_switch_rows:
                is_above_threshold = (
                    int(row["time_s"]) > SWITCH_TIME
                    and int(row["north_queue"]) > 2
                )
                if is_above_threshold and not was_above_threshold:
                    above_threshold_excursions += 1
                was_above_threshold = is_above_threshold

            episode = episode_by_run[key]
            recovery_seconds = int(episode["north_recovery_seconds"])
            result = {
                "traffic_seed": seed,
                "policy": policy,
                "model_seed": model_seed,
                "queue_at_switch_veh": int(switch_row["north_queue"]),
                "longest_sampled_no_north_green_gap_s": (
                    longest_gap_samples * SAMPLE_SECONDS
                ),
                "post_switch_above_2_excursions_900_to_1350": (
                    above_threshold_excursions
                ),
                "repeatedly_above_2": (
                    "true" if above_threshold_excursions >= 2 else "false"
                ),
                "recorded_recovery_duration_s": recovery_seconds,
                "recorded_recovery_time_s": SWITCH_TIME + recovery_seconds,
            }
            comparison.append(result)
            selected_trace[key] = window_rows

    fieldnames = list(comparison[0])
    with COMPARISON_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)

    figure = plt.figure(figsize=(15, 12), layout="constrained")
    outer = figure.add_gridspec(len(TRAFFIC_SEEDS), 1, hspace=0.26)
    maximum_queue = max(
        int(row["north_queue"])
        for rows in selected_trace.values()
        for row in rows
    )

    for panel_index, seed in enumerate(TRAFFIC_SEEDS):
        inner = outer[panel_index].subgridspec(
            2, 1, height_ratios=(4, 0.72), hspace=0.04
        )
        queue_axis = figure.add_subplot(inner[0])
        phase_axis = figure.add_subplot(inner[1], sharex=queue_axis)
        seed_results = [row for row in comparison if row["traffic_seed"] == seed]
        recovery_text = "Recorded recovery (absolute t): " + " | ".join(
            f"{row['policy']}{row['model_seed'] or ''} "
            f"{row['recorded_recovery_time_s']} s"
            for row in seed_results
        )
        queue_axis.set_title(f"Traffic seed {seed}  -  {recovery_text}", loc="left")

        for policy, model_seed, label, color in POLICIES:
            key = (seed, policy, model_seed)
            rows = selected_trace[key]
            times = [int(row["time_s"]) for row in rows]
            queues = [int(row["north_queue"]) for row in rows]
            queue_axis.plot(
                times, queues, color=color, linewidth=1.65,
                marker=".", markersize=2.2, label=label,
            )
            result = next(
                row for row in seed_results
                if row["policy"] == policy and row["model_seed"] == model_seed
            )
            queue_axis.axvline(
                result["recorded_recovery_time_s"],
                color=color, linestyle=(0, (2, 2)), linewidth=1.0, alpha=0.85,
            )
            lane = next(
                index for index, item in enumerate(POLICIES)
                if item[0] == policy and item[1] == model_seed
            )
            for row in rows:
                phase_axis.scatter(
                    int(row["time_s"]), lane,
                    color=PHASE_COLORS[phase_group(row["signal_phase"])],
                    marker="s", s=15, linewidths=0,
                )

        queue_axis.axhline(2, color="#555555", linestyle=":", linewidth=1.1)
        queue_axis.axvline(
            SWITCH_TIME, color="black", linestyle="--", linewidth=1.1
        )
        queue_axis.set_ylabel("North queue (vehicles)")
        queue_axis.set_ylim(-0.5, maximum_queue + 3)
        queue_axis.set_xlim(WINDOW_START, WINDOW_END)
        queue_axis.grid(axis="y", alpha=0.22)
        queue_axis.tick_params(labelbottom=False)
        if panel_index == 0:
            queue_axis.legend(loc="upper left", ncol=3, frameon=False)
            queue_axis.text(
                SWITCH_TIME + 6, maximum_queue + 1.9, "Demand switch (t=900)",
                fontsize=8, va="top",
            )
            queue_axis.text(
                WINDOW_START + 4, 2.4, "2-vehicle threshold",
                color="#555555", fontsize=8, va="bottom",
            )

        phase_axis.axvline(
            SWITCH_TIME, color="black", linestyle="--", linewidth=1.1
        )
        phase_axis.set_yticks(range(len(POLICIES)))
        phase_axis.set_yticklabels([item[2] for item in POLICIES], fontsize=8)
        phase_axis.set_ylim(-0.6, len(POLICIES) - 0.4)
        phase_axis.invert_yaxis()
        phase_axis.set_xlim(WINDOW_START, WINDOW_END)
        phase_axis.set_ylabel("Sampled phase", fontsize=8)
        phase_axis.tick_params(axis="x", labelsize=8)
        phase_axis.grid(axis="x", alpha=0.14)
        if panel_index == len(TRAFFIC_SEEDS) - 1:
            phase_axis.set_xlabel("Simulation time (s)")
        else:
            phase_axis.tick_params(labelbottom=False)

    phase_legend = [
        Line2D(
            [0], [0], marker="s", linestyle="None", markersize=6,
            markerfacecolor=color, markeredgecolor="none", label=label,
        )
        for label, color in (
            ("NS green (north-serving)", PHASE_COLORS["NS_green"]),
            ("EW green", PHASE_COLORS["EW_green"]),
            ("Clearance", PHASE_COLORS["clearance"]),
            ("Yellow", PHASE_COLORS["yellow"]),
            ("All red", PHASE_COLORS["all_red"]),
        )
    ]
    figure.legend(
        handles=phase_legend, loc="outside lower center", ncol=5, frameon=False
    )
    figure.suptitle(
        "Phase 7 reversal: north queue and actual sampled signal phases",
        fontsize=15,
    )
    figure.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    grouped_results = {
        (policy, model_seed): [
            row for row in comparison
            if row["policy"] == policy and row["model_seed"] == model_seed
        ]
        for policy, model_seed, _, _ in POLICIES
    }

    def values(policy, model_seed, field):
        return ", ".join(
            str(row[field]) for row in grouped_results[(policy, model_seed)]
        )

    table_rows = []
    for row in comparison:
        label = next(
            item[2] for item in POLICIES
            if item[0] == row["policy"] and item[1] == row["model_seed"]
        )
        table_rows.append(
            f"| {row['traffic_seed']} | {label} | {row['queue_at_switch_veh']} | "
            f"{row['longest_sampled_no_north_green_gap_s']} | "
            f"{row['post_switch_above_2_excursions_900_to_1350']} | "
            f"{row['recorded_recovery_duration_s']} | "
            f"{row['recorded_recovery_time_s']} |"
        )

    findings = f"""# Selected-seed reversal comparison

## Observed patterns

This descriptive comparison uses only the existing `trace.csv` and `episodes.csv` for traffic seeds 701, 707, and 718; no simulation or training was run. The figure shows the 5-second trace samples from t=600 to 1350. The north-serving phase is `NS_green`. The demand switch is at t=900, and the horizontal reference is a north queue of two vehicles.

Across traffic seeds 701, 707, and 718, DQN seed 11 had queues of {values("DQN", "11", "queue_at_switch_veh")} vehicles at t=900, longest sampled no-`NS_green` gaps of {values("DQN", "11", "longest_sampled_no_north_green_gap_s")} s, and {values("DQN", "11", "post_switch_above_2_excursions_900_to_1350")} above-2 excursions. DQN seed 22 had switch queues of {values("DQN", "22", "queue_at_switch_veh")}, gaps of {values("DQN", "22", "longest_sampled_no_north_green_gap_s")} s, and {values("DQN", "22", "post_switch_above_2_excursions_900_to_1350")} excursions. Queue-actuated control had switch queues of {values("actuated", "", "queue_at_switch_veh")}, gaps of {values("actuated", "", "longest_sampled_no_north_green_gap_s")} s, and {values("actuated", "", "post_switch_above_2_excursions_900_to_1350")} excursions. In seed order 701, 707, 718, DQN seed 11 had at least two separate above-threshold runs in all three windows; DQN seed 22 did so in none; actuated did so only for seed 718.

The excursion count uses sampled queue values strictly after t=900; "repeatedly" means at least two separate above-threshold runs in the plotted window. The no-green gap is the count of consecutive non-`NS_green` samples multiplied by five seconds. It is a sampling-based estimate, not a continuously observed phase duration.

| Traffic seed | Policy | Queue at t=900 (veh) | Longest no-NS-green sampled gap (s) | Above-2 excursions, t=900 to 1350 | Recovery duration (s) | Recovery time (t=900 + duration) |
|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(table_rows)}

Recovery markers use each run's recorded `north_recovery_seconds` from `episodes.csv`, added to t=900. In the selected runs, DQN seed 11 records recovery at t=1318, 1301, and 1250 for traffic seeds 701, 707, and 718 respectively; DQN seed 22 at t=960, 1000, and 1002; and queue-actuated at t=960, 989, and 1006.

## Causal hypotheses (not established)

DQN seed 11's gaps were longer than DQN seed 22's in all three selected runs, alongside repeated above-threshold queue excursions. This is compatible with delayed or less frequent north-serving green contributing to sustained queues. These traces alone do not establish that mechanism: the queue is already elevated at the switch in some runs, and phase choices, incoming demand, prior queue state, and policy behavior change together. The three selected traffic seeds are descriptive examples, not a causal or population-level estimate.

## Files

- Figure: `selected_seeds_queues_phases.png`
- Row-level comparison: `selected_seeds_comparison.csv`
- Analysis script: `scripts/nchu_reversal_seed_comparison.py`
"""
    FINDINGS_PATH.write_text(findings)
    for path in (FIGURE_PATH, COMPARISON_PATH, FINDINGS_PATH):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
