"""Import complete manual survey tables into finite signal plans and demand."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

from nchu_demand import ARMS, FIELDS, KEYS, PARKING_KEYS, load_counts
from nchu_signal_plan import SignalPlan

FORWARD_SIDES = {"N": ("west", "east"), "E": ("north", "south"),
                 "S": ("east", "west"), "W": ("south", "north")}


def read_table(folder, name, session):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not fields or len(set(fields)) != len(fields) or not {"session_id", "source"} <= set(fields):
            raise ValueError(f"Missing or duplicate headers in {name}")
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"Inconsistent CSV columns in {name}")
    rows = [{k: v.strip() for k, v in row.items()} for row in rows]
    selected = [r for r in rows if r.get("session_id") == session]
    if not selected:
        raise ValueError(f"No rows for {session} in {name}; templates are not observations")
    if any(not r.get("source", "").strip() for r in selected):
        raise ValueError(f"Missing row provenance in {name}")
    return selected


def import_survey(folder, out, session_id, basis, flashing_policy=None, exclude_parking=False, signals_only=False):
    folder, out = Path(folder), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; survey conversions are not overwritten")
    sessions = read_table(folder, "sessions.csv", session_id)
    if len(sessions) != 1 or sessions[0]["site"] != "nchu_gate":
        raise ValueError("Require one NCHU session")
    session = sessions[0]
    stamp = datetime.fromisoformat(session["started_at"])
    if stamp.utcoffset() != timedelta(hours=8):
        raise ValueError("Session start must include Taiwan UTC+08:00")
    if not signals_only and (stamp.minute % 15 or stamp.second or stamp.microsecond):
        raise ValueError("Counts session must start on a Taiwan quarter-hour boundary")
    if basis == "observed" and session.get("period") == "synthetic":
        raise ValueError("An explicitly synthetic session cannot be relabeled observed")
    duration = float(session["duration_s"])
    source = f"{basis}:{session_id}:{session['source']}"
    events = [{"elapsed_s": float(r["elapsed_s"]), "signal_id": r["signal_id"],
               "state": r["state"], "source": r["source"]}
              for r in read_table(folder, "signal_events.csv", session_id)]
    document = {"schema_version": 1, "basis": basis, "session_id": session_id,
                "source": source, "started_at": stamp.isoformat(), "duration_s": duration,
                "flashing_policy": flashing_policy, "events": events,
                "unobserved_P_crossing": "Modeled pedestrian connection, not a recorded field signal"}
    plan = SignalPlan(document)
    if signals_only:
        if exclude_parking:
            raise ValueError("--exclude-parking has no meaning for a signals-only import")
        out.mkdir(parents=True, exist_ok=True)
        (out / "signal_plan.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        manifest = {"basis": basis, "session_id": session_id, "duration_s": duration,
                    "counts_exported": False, "raw_sha256": {
                        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                        for name in ("sessions.csv", "signal_events.csv")},
                    "note": "Signal-only data. Supply separately labeled demand; no missing count was imputed."}
        (out / "survey_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    buckets, directions = {}, {}

    def interval(row):
        start, end = int(row["interval_start_s"]), int(row["interval_end_s"])
        if start < 0 or start % 900 or end != start + 900 or end > duration:
            raise ValueError("Require complete contiguous 900 s count bins within the session")
        return start

    def count(row):
        n = int(row["count"])
        if n < 0:
            raise ValueError("Counts cannot be negative")
        return n

    def put(start, key, n):
        bucket = buckets.setdefault(start, {})
        if key in bucket:
            raise ValueError(f"Duplicate movement at {start}: {key}")
        bucket[key] = n

    for row in read_table(folder, "turn_counts.csv", session_id):
        key = row["arm"], row["exit"], row["mode"]
        if key not in KEYS or key[2] == "pedestrian":
            raise ValueError("Invalid main-road vehicle movement")
        put(interval(row), key, count(row))
    names = ["sessions.csv", "signal_events.csv", "turn_counts.csv", "pedestrian_counts.csv"]
    if exclude_parking:
        if not session.get("coverage_notes", "").strip():
            raise ValueError("Excluding unobserved parking requires explicit coverage_notes")
    else:
        names.append("parking_counts.csv")
        for row in read_table(folder, "parking_counts.csv", session_id):
            key = row["arm"], row["exit"], row["mode"]
            if key not in PARKING_KEYS:
                raise ValueError("Forbidden parking movement (no cars, U-turns or P->S)")
            put(interval(row), key, count(row))
    for row in read_table(folder, "pedestrian_counts.csv", session_id):
        start, arm = interval(row), row["crossing"]
        if arm not in ARMS:
            raise ValueError("Unconfirmed pedestrian crossing")
        sides = FORWARD_SIDES[arm]
        direction = row["from_side"], row["to_side"]
        if direction not in (sides, sides[::-1]):
            raise ValueError("Invalid pedestrian crossing direction")
        key = start, arm, direction
        if key in directions:
            raise ValueError("Duplicate directional pedestrian count")
        directions[key] = count(row)
    expected = KEYS | (set() if exclude_parking else PARKING_KEYS)
    if not buckets or sorted(buckets) != list(range(0, max(buckets) + 900, 900)):
        raise ValueError("Count bins must start at zero and be contiguous")
    direction_rows = []
    for start in sorted(buckets):
        for arm in ARMS:
            sides = FORWARD_SIDES[arm]
            if any((start, arm, d) not in directions for d in (sides, sides[::-1])):
                raise ValueError("Both pedestrian directions must be explicitly counted")
            forward, reverse = directions[start, arm, sides], directions[start, arm, sides[::-1]]
            put(start, (arm, arm, "pedestrian"), forward + reverse)
            direction_rows.append({"start": start, "arm": arm, "forward": forward, "reverse": reverse})
        if set(buckets[start]) != expected:
            raise ValueError(f"Incomplete interval {start}; unknown values are never filled as zero")
    if len(directions) != len(buckets) * 8:
        raise ValueError("Pedestrian and vehicle intervals differ")
    out.mkdir(parents=True, exist_ok=True)
    counts = out / "counts.csv"
    with counts.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for start, bucket in sorted(buckets.items()):
            for (arm, dest, mode), n in sorted(bucket.items()):
                writer.writerow(["nchu_gate", basis, source, stamp.isoformat(), start, arm, dest, mode, n])
    load_counts(counts)
    (out / "signal_plan.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    (out / "pedestrian_directions.json").write_text(json.dumps(direction_rows, indent=2) + "\n", encoding="utf-8")
    manifest = {"basis": basis, "session_id": session_id, "duration_s": plan.duration_ticks * 0.2,
                "parking_scope": "excluded, not imputed zero" if exclude_parking else "recorded movements included",
                "pedestrian_order": "forward = input edge -> crossing -> output edge; reverse retains the opposite direction",
                "raw_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names},
                "note": "Signal/network conflicts are validated again when binding this plan to a generated network."}
    (out / "survey_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--session", required=True)
    parser.add_argument("--basis", required=True, choices=("observed", "synthetic"))
    parser.add_argument("--flashing-policy", choices=("clearance_only",))
    parser.add_argument("--exclude-parking", action="store_true")
    parser.add_argument("--signals-only", action="store_true", help="Import only session and signals, without filling unknown traffic counts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(import_survey(args.folder, args.out, args.session, args.basis,
                                  args.flashing_policy, args.exclude_parking, args.signals_only), indent=2))
