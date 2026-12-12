"""Single-decision interventions on the balanced 1105 development case."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from nchu_env import GateEnv
from nchu_test_policies import profile_file
from nchu_train import save_csv
from residual import dispatch

SCENARIOS = (
    "Queue",
    "Trend",
    "skip10",
    "skip40",
    "skip180",
    "only10",
    "only40",
    "only180",
    "first_two",
    "delay60",
)


def choose(case, t, base, trend):
    if case == "Queue":
        return base
    if case.startswith("skip"):
        return base if t == int(case[4:]) else trend
    if case.startswith("only"):
        return trend if t == int(case[4:]) else base
    if case == "first_two":
        return trend if t in (10, 40) else base
    if case == "delay60":
        return base if t < 60 else trend
    return trend


def replay(case):
    trace = []
    with TemporaryDirectory() as tmp:
        env = GateEnv(profile_file("balanced", Path(tmp)))
        try:
            env.reset(seed=1105)
            while True:
                t = env.time
                base, trend, key = dispatch(env, "Trend", {})
                action = choose(case, t, base, trend)
                veh = env.conn.vehicle
                present = "car_16" in veh.getIDList()
                trace.append(
                    {
                        "case": case,
                        "t": t,
                        "phase": env.signal.phase,
                        "queues": sum(env.queues),
                        "baseline": base,
                        "trend": trend,
                        "action": action,
                        "state": key or "",
                        "car16_lane": veh.getLaneID("car_16") if present else "",
                        "car16_wait": veh.getWaitingTime("car_16") if present else "",
                    }
                )
                _, _, term, trunc, info = env.step(action)
                if term or trunc:
                    return dict(
                        case=case,
                        changes=" ".join(
                            str(r["t"]) for r in trace if r["baseline"] != r["action"]
                        ),
                        **info,
                    ), trace
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(replay, SCENARIOS))
    if len({r["route_sha256"] for r, _ in runs}) != 1:
        raise ValueError("Unpaired traffic")
    save_csv(args.out / "cases.csv", [r for r, _ in runs])
    save_csv(
        args.out / "trace.csv", [e for _, trace in runs for e in trace if e["t"] <= 600]
    )
