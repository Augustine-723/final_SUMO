"""Local-only control centre. One SUMO job at a time, results kept on disk."""

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

from nchu_demand import ROOT, load_counts

HOME = ROOT / "results/control"
LEARN = ["DQN", "PPO", "DoubleDQN", "MaskablePPO"]
EXTRAS = ("Trend", "ResidualQ", "ResidualPed")
CLEARANCE = ("Queue", "Trend", "TieSwitch", "Arrival", "TieDQN", "Residual300")
METHODS = ["Queue", "Fixed", "MaxPressure", *LEARN, *EXTRAS, *CLEARANCE[2:]]
PROFILES = json.loads((ROOT / "configs/phase7.json").read_text())["profiles"]
FILES = [
    "config.json",
    "training.csv",
    "validation.csv",
    "selection.json",
    "events.jsonl",
    "demand.csv",
    "geometry.csv",
    "log.txt",
]


def status(folder):
    if (folder / "done").exists():
        return "完成"
    if server.active == folder and server.proc.poll() is None:
        return "執行中"
    return "中斷或失敗"


def start(data):
    if server.active and status(server.active) == "執行中":
        raise ValueError("請等待目前工作完成")
    if set(data) - {
        "methods",
        "runs",
        "sample",
        "mode",
        "profile",
        "point",
        "traffic",
        "rng",
        "episodes",
        "seed",
        "features",
        "geometry",
        "demand",
    }:
        raise ValueError("Unknown configuration field")
    if (
        data["point"] not in ("best", "midpoint", "final", "study", "clearance")
        or type(data["sample"]) is not bool
    ):
        raise ValueError("Invalid checkpoint or sampling mode")
    features = data.get("features", {})
    if not isinstance(features, dict) or any(
        k not in ("extended", "balanced", "exclusive") or type(v) is not bool
        for k, v in features.items()
    ):
        raise ValueError("Invalid feature options")
    methods = data["methods"]
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in METHODS for m in methods)
    ):
        raise ValueError("請選擇控制器")
    if data["seed"] not in [11, 22, 33] or data["profile"] not in PROFILES:
        raise ValueError("Invalid seed/profile")
    if any(
        type(data[k]) != int or not 0 <= data[k] <= 2147483647
        for k in ("traffic", "rng")
    ):
        raise ValueError("請輸入有效的非負整數種子")
    if data["mode"] == "train":
        if (
            len(methods) != 1
            or methods[0] not in LEARN
            or data["episodes"] not in [3, 15, 30, 90]
        ):
            raise ValueError("請選一個學習模型")
        data.update(runs={}, profile="Phase6", point="train", sample=False)
    elif data["mode"] == "eval":
        if data["point"] == "clearance":
            if (
                not set(methods).issubset(CLEARANCE)
                or data["runs"]
                or data["sample"]
                or features.get("exclusive")
                or data.get("geometry")
            ):
                raise ValueError("清空實驗請使用內建路網、一般行人時相及指定控制器")
            if "TieDQN" in methods and data["seed"] not in (11, 22):
                raise ValueError("TieDQN 請選訓練種子 11 或 22")
        elif set(CLEARANCE[2:]).intersection(methods):
            raise ValueError("請選擇路口清空實驗")
        elif data["point"] != "final" and set(EXTRAS).intersection(methods):
            raise ValueError("殘差控制與趨勢對照請選最終模型")
        if data["point"] == "study" and (
            data["runs"]
            or data["sample"]
            or not set(methods).issubset({"Queue", "DoubleDQN", "MaskablePPO"})
            or not set(methods).intersection({"DoubleDQN", "MaskablePPO"})
            or len(set(methods)) != len(methods)
        ):
            raise ValueError(
                "配對診斷請使用內建 DoubleDQN 或 MaskablePPO，可加選 Queue"
            )

        for name in methods:
            if name not in LEARN:
                continue
            run = data["runs"].get(name)
            if run:
                if not re.fullmatch(r"\d{20}", run):
                    raise ValueError("Invalid run")
                parent = HOME / run
                cfg = json.loads((parent / "config.json").read_text())
                if (
                    status(parent) != "完成"
                    or cfg["mode"] != "train"
                    or cfg["methods"] != [name]
                    or cfg["seed"] != data["seed"]
                    or data["point"] not in ["final", "best"]
                ):
                    raise ValueError("訓練紀錄或種子不相符")
            elif data["point"] != "study" and data["point"] not in (
                "final",
                "midpoint" if name in ("DQN", "PPO") else "best",
            ):
                raise ValueError(f"{name} 需先訓練相同種子，或選擇可用的模型版本")
    else:
        raise ValueError("Invalid mode")
    folder = HOME / datetime.now().strftime("%Y%m%d%H%M%S%f")
    folder.mkdir()
    for key in ["demand", "geometry"]:
        content = data.pop(key, "")
        if content:
            if data["mode"] != "eval":
                raise ValueError("自訂輸入僅用於評估")
            file = folder / (key + ".csv")
            file.write_text(content, encoding="utf-8")
            if key == "demand":
                bins = load_counts(file)
                if len(bins) > 8 or sum(sum(v.values()) for v in bins.values()) > 15000:
                    raise ValueError("每次最多 8 個時段、15000 筆需求")
                data["profile"] = "CSV"
            else:
                data["custom"] = True
    (folder / "config.json").write_text(json.dumps(data))
    with (folder / "log.txt").open("w") as log:
        server.proc = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "scripts/control_job.py"), str(folder)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    server.active = folder
    return folder.name


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if (
            self.headers.get("Origin") != server.url
            or self.path != "/start"
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 2000000:
                raise ValueError("輸入檔案過大")
            self.reply(start(json.loads(self.rfile.read(size))))
        except (ValueError, KeyError, OSError, TypeError, AttributeError) as error:
            self.reply(str(error), code=400)

    def do_GET(self):
        if self.headers.get("Host") != server.url[7:]:
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/":
            return self.reply((ROOT / "control/index.html").read_bytes(), "text/html")
        if path in ("/app.js", "/motion.js"):
            return self.reply(
                (ROOT / "control" / path[1:]).read_bytes(), "text/javascript"
            )
        if path == "/history":
            return self.reply(
                [
                    dict(
                        id=p.name,
                        state=status(p),
                        **json.loads((p / "config.json").read_text()),
                    )
                    for p in sorted(HOME.iterdir(), reverse=True)
                    if (p / "config.json").exists()
                ]
            )
        if path == "/audit":
            with (ROOT / "experiments/control/ppo22.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path == "/diagnosis":
            result = {}
            for name in ("cases", "trace"):
                with (
                    ROOT / f"experiments/residual/diagnosis/{name}.csv"
                ).open() as stream:
                    result[name] = list(csv.DictReader(stream))
            return self.reply(result)
        if path == "/holdout":
            with (ROOT / "experiments/residual/holdout/summary.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path == "/confirm":
            with (ROOT / "experiments/residual/confirm/summary.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path == "/residual":
            with (ROOT / "experiments/residual/summary.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path == "/study":
            with (ROOT / "experiments/control/trial/summary.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path == "/archive":
            with (ROOT / "experiments/control/summary.csv").open() as stream:
                return self.reply(list(csv.DictReader(stream)))
        if path in ["/geometry.csv", "/demand.csv"]:
            src = (
                "sumo/nchu/geometry.csv"
                if path == "/geometry.csv"
                else "data/nchu/offpeak_synthetic.csv"
            )
            return self.reply((ROOT / src).read_bytes(), "text/csv")
        match = re.fullmatch(r"/(\d{20})/([a-z.]+|\d+)", path)
        if match:
            run, key = match.groups()
            folder = HOME / run
            if key in FILES and (folder / key).is_file():
                return self.reply((folder / key).read_bytes(), "text/plain")
            if key.isdigit() and (folder / "config.json").exists():
                state = status(folder)
                events = folder / "events.jsonl"
                batch = []
                if events.exists():
                    with events.open("rb") as f:
                        f.seek(int(key))
                        for _ in range(100):
                            line = f.readline()
                            if not line.endswith(b"\n"):
                                break
                            batch.append(json.loads(line))
                            key = f.tell()
                return self.reply({"state": state, "offset": key, "events": batch})
        self.send_error(404)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    HOME.mkdir(parents=True, exist_ok=True)
    server = HTTPServer(("127.0.0.1", parser.parse_args().port), Handler)
    server.url = f"http://127.0.0.1:{server.server_port}"
    server.active = None
    print(server.url, flush=True)
    try:
        server.serve_forever()
    finally:
        if server.active and server.proc.poll() is None:
            server.proc.terminate()
            server.proc.wait()
        server.server_close()
