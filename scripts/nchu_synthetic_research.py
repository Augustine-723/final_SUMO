"""Create explicitly synthetic asynchronous signals and complete survey tables."""
import argparse
import csv
from pathlib import Path

from nchu_demand import KEYS, PARKING_KEYS
from nchu_field import import_survey


def create(out):
    out = Path(out)
    raw = out / "raw"
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty directory to preserve previous results")
    raw.mkdir(parents=True, exist_ok=True)
    session, source = "synthetic_async_v1", "engineering_fixture_not_field_observation"

    def write(name, fields, rows):
        with (raw / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows({"session_id": session, "source": source, **r} for r in rows)

    write("sessions.csv", ["session_id", "site", "started_at", "duration_s", "period", "source", "coverage_notes", "notes"],
          [{"site": "nchu_gate", "started_at": "2026-12-14T09:00:00+08:00", "duration_s": 1800,
            "period": "synthetic", "coverage_notes": "All main and parking movements; NOT a field survey"}])
    events = []
    for base in range(0, 1800, 60):
        for a in "NESW":
            vehicle = [(0, "red"), (28, "green"), (52, "yellow"), (55, "red")] if a in "NS" else [
                (0, "green"), (22, "yellow"), (25, "red")]
            people = [(0, "red"), (3, "green"), (17, "green_flashing"), (20, "red")] if a in "NS" else [
                (0, "red"), (32, "green"), (44, "green_flashing"), (48, "red")]
            for kind, sequence in (("veh", vehicle), ("ped", people)):
                for t, state in sequence:
                    channel = f"{kind}_{a}"
                    # No redundant unchanged state at the next cycle boundary.
                    previous = next((e["state"] for e in reversed(events) if e["signal_id"] == channel), None)
                    if previous != state:
                        events.append({"elapsed_s": base + t, "signal_id": channel, "state": state})
    write("signal_events.csv", ["session_id", "elapsed_s", "signal_id", "state", "source", "notes"], events)
    fields = ["session_id", "interval_start_s", "interval_end_s", "arm", "exit", "mode", "count", "source", "notes"]
    for name, keys in (("turn_counts.csv", {k for k in KEYS if k[2] != "pedestrian"}), ("parking_counts.csv", PARKING_KEYS)):
        write(name, fields, [{"interval_start_s": 0, "interval_end_s": 900, "arm": a, "exit": b, "mode": m, "count": 6}
                            for a, b, m in sorted(keys)])
    people = []
    for a in "NESW":
        sides = ("west", "east") if a in "NS" else ("north", "south")
        for src, dest in (sides, sides[::-1]):
            people.append({"interval_start_s": 0, "interval_end_s": 900, "crossing": a,
                           "from_side": src, "to_side": dest, "count": 6})
    write("pedestrian_counts.csv", ["session_id", "interval_start_s", "interval_end_s", "crossing", "from_side", "to_side", "count", "source", "notes"], people)
    return import_survey(raw, out / "prepared", session, "synthetic", "clearance_only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(create(args.out))
