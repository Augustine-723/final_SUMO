"""Paired PPO diagnostic on archived Phase 6 policies. Never change training."""

import argparse
import json
from pathlib import Path
from statistics import mean

from control_job import main
from nchu_train import save_csv


def audit(root, seeds):
    rows = []
    for traffic in seeds:
        hashes = set()
        for point, sample, rng in [
            ("final", False, 42),
            ("midpoint", False, 42),
            ("final", True, 42),
            ("final", True, 43),
        ]:
            folder = root / f"{traffic}-{point}-{sample}-{rng}"
            folder.mkdir(parents=True)
            methods = ["Queue", "PPO"] if point == "final" and not sample else ["PPO"]
            cfg = {
                "mode": "eval",
                "methods": methods,
                "profile": "directional",
                "seed": 22,
                "point": point,
                "sample": sample,
                "rng": rng,
                "runs": {},
                "traffic": traffic,
            }
            (folder / "config.json").write_text(json.dumps(cfg))
            main(folder)
            for name in methods:
                with (folder / "events.jsonl").open() as f:
                    events = [
                        event
                        for line in f
                        if (event := json.loads(line))["method"] == name
                    ]
                metrics = events[-1]["result"]
                hashes.add(metrics["route_sha256"])
                steps = events[1:-1]
                if len(steps) != 540:
                    raise ValueError("Incomplete trace")
                rows.append(
                    dict(
                        method=name,
                        point=point if name == "PPO" else "",
                        sample=sample,
                        rng=rng if sample else "",
                        ew_requests=sum(e["action"] == 0 for e in steps),
                        mean_ew_probability=mean(e["probability"][0] for e in steps)
                        if name == "PPO"
                        else "",
                        **metrics,
                    )
                )
        if len(hashes) != 1:
            raise ValueError("Mismatch in paired routes")
        save_csv(root / "audit.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(701, 706)))
    args = parser.parse_args()
    audit(args.out, args.seeds)
