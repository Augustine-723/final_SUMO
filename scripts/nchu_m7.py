"""Detached 55-minute M7 batches. Start/status never automatically retry failed studies."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from uuid import uuid4

from nchu_demand import ROOT
from nchu_m4_data import verify, verify_runtime
from nchu_m7_lock import StudyBusy, StudyLock

LIVE = ROOT / "docs/progress/2026-12-15-m7-live.md"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def save(path, value):
    """Unique temporary name also tolerates independent read-only status clients."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def progress(root, conf):
    rows = []
    for category, seeds in (("pilots", [11]), ("models", conf["training_seeds"])):
        for algorithm in conf["algorithms"]:
            for seed in seeds:
                path = root / category / f"{algorithm}-{seed}" / "state.json"
                state = read(path) if path.exists() else {}
                rows.append({"category": category, "algorithm": algorithm, "seed": seed,
                    "episodes": state.get("completed_episodes", 0),
                    "target": conf["pilot_episodes" if category == "pilots" else "episodes"],
                    "status": state.get("status", "not_started"), "checkpoint": state.get("checkpoint"),
                    "last_episode_wall_s": state.get("last_episode_wall_s")})
    return rows


def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE; never terminate
        if not handle:
            return ctypes.get_last_error() == 5  # Unknown access => conservatively busy
        try:
            return api.WaitForSingleObject(handle, 0) == 258
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def snapshot(root):
    contract = verify(root)
    active = root / "active-run.json"
    record = read(active) if active.exists() else {"status": "not_started"}
    try:
        with StudyLock(root):
            locked = False
    except StudyBusy:
        locked = True
    alive = pid_alive(record.get("pid"))
    return {"root": str(root), "contract_sha256": contract["contract_sha256"],
            "lock_held": locked, "pid_alive": alive,
            "observed_status": "running_or_launching" if locked else
                ("starting" if record["status"] == "starting" and alive else
                 "interrupted" if record["status"] in ("starting", "running") else record["status"]),
            "run": record, "progress": progress(root, contract["config"])}


def handoff(root, record, rows):
    lines = ["# M7 即時交接（由背景程序自動更新）", "",
        f"更新：{now()}", f"\nStudy：`{root}`", f"\n協定：`{record['contract_sha256']}`",
        f"\n批次：`{record['run_id']}`；PID：`{record['pid']}`；狀態：`{record['status']}`",
        f"\n開始：{record['started_at']}；55 分鐘截止：{record['deadline_at']}",
        f"\n日誌：`{record['log']}`", "",
        "程序狀態以 status 指令的 OS 鎖及 PID 檢查為準；本文件可能在突然斷電後保留舊狀態。", "",
        "| 分類 | 演算法 | 種子 | 完成回合 | 狀態 |", "|---|---|---|---|---|"]
    lines += [f"| {r['category']} | {r['algorithm']} | {r['seed']} | {r['episodes']}/{r['target']} | {r['status']} |" for r in rows]
    lines += ["", "```powershell", "conda activate sumo_rl",
        f'python scripts/nchu_m7.py status --root "{root}"',
        "# 只有程序已停止、來源與版本一致且無品質失敗時，才續跑下一批：",
        f'python scripts/nchu_m7.py start --root "{root}"', "```", "",
        "獨立背景程序；每次 start 只執行一批 55 分鐘，不自動串接多批。",
        "未完成回合捨棄，從完整 checkpoint 續跑。不要刪鎖檔或另啟直接 train 繞過鎖。",
        "目前為合成資料；完整研究說明見 [M7 執行節點](2026-12-15-m7.md)。", ""]
    temp = LIVE.with_name(LIVE.name + ".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(LIVE)


def start(root):
    contract = verify(root)
    verify_runtime(root, contract)
    with StudyLock(root):
        active = root / "active-run.json"
        previous = read(active) if active.exists() else {}
        if previous.get("status") == "starting" and pid_alive(previous.get("pid")):
            raise StudyBusy("Worker is starting; inspect status instead of launching another")
        rows = progress(root, contract["config"])
        if any(r["status"] == "failed_quality_check" for r in rows) or previous.get("status") == "failed":
            raise ValueError("Previous batch failed; inspect evidence and diagnose before resuming")
        if all(r["episodes"] >= r["target"] for r in rows):
            return {"status": "training_complete", "message": "All budgets complete; do not launch more training"}
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        folder = root / "batches" / run_id
        folder.mkdir(parents=True)
        log_path = folder / "worker.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--root", str(root), "--run-id", run_id]
        options = {"cwd": str(ROOT), "stdin": subprocess.DEVNULL, "close_fds": True}
        if os.name == "nt":
            options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            options["startupinfo"] = subprocess.STARTUPINFO()
            options["startupinfo"].dwFlags |= subprocess.STARTF_USESHOWWINDOW
            options["startupinfo"].wShowWindow = 0
        else:
            options["start_new_session"] = True
        with log_path.open("ab", buffering=0) as log:
            child = subprocess.Popen(command, stdout=log, stderr=log, **options)
        record = {"run_id": run_id, "pid": child.pid, "status": "starting", "started_at": now(),
                  "contract_sha256": contract["contract_sha256"], "budget_minutes": 55,
                  "log": str(log_path), "record": str(folder / "run.json"),
                  "launcher_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()}
        save(folder / "run.json", record)
        save(active, record)
    return record


def worker(root, run_id):
    # Launcher briefly owns the same lock while publishing this PID/run pointer.
    lock = StudyLock(root)
    for attempt in range(100):
        try:
            lock.__enter__()
            break
        except StudyBusy:
            if attempt == 99:
                raise
            time.sleep(0.1)
    try:
        record = read(root / "active-run.json")
        if record["run_id"] != run_id or record["pid"] != os.getpid():
            raise ValueError("Worker does not own the active run reservation")
        started = time.monotonic()
        deadline = started + 55 * 60
        record.update(status="running", worker_started_at=now(),
                      deadline_at=(datetime.now(timezone(timedelta(hours=8))) + timedelta(minutes=55)).isoformat())
        stop = threading.Event()
        contract = verify(root)
        verify_runtime(root, contract)

        def update():
            record["heartbeat_at"] = now()
            rows = progress(root, contract["config"])
            record["progress"] = rows
            save(record["record"], record)
            save(root / "active-run.json", record)
            handoff(root, record, rows)

        def heartbeat():
            while not stop.wait(15):
                try:
                    update()
                except Exception:
                    traceback.print_exc()

        update()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        outcome = {}
        try:
            from nchu_m4 import run_training
            result = run_training(root, deadline)
            outcome["status"] = "complete" if all(r["episodes"] >= r["target"] for r in result["rows"]) else "paused"
        except BaseException as exc:
            outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        finally:
            stop.set()
            thread.join()
            record.update(outcome)
            record.update(finished_at=now(), wall_s=time.monotonic() - started)
            update()
        return 1 if record["status"] == "failed" else 0
    finally:
        lock.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "worker":
        return worker(root, args.run_id)
    try:
        result = start(root) if args.command == "start" else snapshot(root)
    except StudyBusy as exc:
        print(json.dumps({"status": "already_running", "message": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
