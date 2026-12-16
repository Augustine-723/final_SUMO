"""Unbounded wall-clock orchestration of the unchanged frozen v5 training API.

The user's 2026-12-16 instruction supersedes the earlier per-batch wall limit.
Learning budgets, environment, schedules, checkpoints and quality gates stay frozen.
"""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from uuid import uuid4

from nchu_demand import ROOT
from nchu_m4_data import verify, verify_runtime, sha
from nchu_m7 import LIVE, now, save, read, progress, pid_alive, snapshot
from nchu_m7_lock import StudyBusy, StudyLock


def check_checkpoints(root, contract):
    rows = progress(root, contract['config'])
    for row in rows:
        base = root / row['category'] / f"{row['algorithm']}-{row['seed']}"
        state_path = base / 'state.json'
        if not state_path.exists():
            continue
        state = read(state_path)
        if state['contract_sha256'] != contract['contract_sha256']:
            raise ValueError('State belongs to a different frozen experiment')
        if state.get('checkpoint'):
            folder = base / state['checkpoint']
            meta = read(folder / 'metadata.json')
            if (meta['contract_sha256'] != contract['contract_sha256']
                    or meta['algorithm'] != row['algorithm'] or meta['model_seed'] != row['seed']
                    or meta['num_timesteps'] != row['episodes'] * 540):
                raise ValueError('Checkpoint identity or interaction budget differs')
            for name, expected in meta['artifact_sha256'].items():
                if sha(folder / name) != expected:
                    raise ValueError(f'Checkpoint artifact changed: {folder / name}')
    return rows


def train_to_completion(root):
    from nchu_m4 import run_training
    # Execution-policy override only. No environment/RL source or frozen file is edited.
    result = run_training(root, math.inf)
    if not result['rows'] or not all(r['episodes'] >= r['target'] for r in result['rows']):
        raise RuntimeError('Trainer returned before every pilot/formal budget completed')
    return result


def write_handoff(root, record, rows):
    count = sum(r['episodes'] for r in rows if r['category'] == 'models')
    lines = ['# M7 即時交接（連續訓練，自動更新）', '', f'更新：{now()}', '',
        f'Study：`{root}`', '', f"協定：`{record['contract_sha256']}`", '',
        f"Run：`{record['run_id']}`；PID：`{record['pid']}`；狀態：`{record['status']}`", '',
        f"開始：{record['started_at']}；無牆鐘截止，正式總預算 180 回合。", '',
        '使用者於 2026-12-16 明確取消分批／55 分鐘限制。只改執行層，v5 訓練協定與品質門檻保持不變。', '',
        f'正式進度：**{count}／180**。', '', f"日誌：`{record['log']}`", '',
        '| 分類 | 演算法 | 種子 | 回合 | 狀態 |', '|---|---|---|---|---|']
    lines += [f"| {r['category']} | {r['algorithm']} | {r['seed']} | {r['episodes']}/{r['target']} | {r['status']} |" for r in rows]
    lines += ['', '```powershell', 'conda activate sumo_rl',
        f'python scripts/nchu_m7_continuous.py status --root "{root}"',
        '# 僅在程序已停止、無品質失敗且版本相符時續跑：',
        f'python scripts/nchu_m7_continuous.py start --root "{root}"', '```', '',
        '先查 OS 鎖與 PID，不要重複啟動。失敗仍會停止並保存證據，不盲目重試。',
        '完成訓練不代表選模／最終測試或策略收斂；本入口不執行 M8。', '',
        '[本輪進度](2026-12-16-m7-continuous.md)。', '']
    temp = LIVE.with_name(LIVE.name + '.continuous.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(LIVE)


def start(root):
    contract = verify(root)
    verify_runtime(root, contract)
    with StudyLock(root):
        active = root / 'active-run.json'
        previous = read(active) if active.exists() else {}
        if previous.get('status') == 'starting' and pid_alive(previous.get('pid')):
            raise StudyBusy('Another worker is starting; inspect status')
        rows = check_checkpoints(root, contract)
        if previous.get('status') == 'failed' or any(r['status'] == 'failed_quality_check' for r in rows):
            raise ValueError('Previous quality/runtime failure requires diagnosis before resume')
        if all(r['episodes'] >= r['target'] for r in rows):
            return {'status': 'training_complete', 'message': 'No remaining training budget'}
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-continuous-' + uuid4().hex[:8]
        folder = root / 'batches' / run_id
        folder.mkdir(parents=True)
        log_path = folder / 'worker.log'
        record = {'run_id': run_id, 'status': 'starting', 'started_at': now(),
            'contract_sha256': contract['contract_sha256'], 'execution_mode': 'continuous_until_all_models_complete',
            'budget_minutes': None, 'deadline_at': None, 'initial_progress': rows,
            'log': str(log_path), 'record': str(folder / 'run.json'),
            'launcher_sha256': sha(__file__),
            'execution_policy': 'User 2026-12-16: no batching, finish all remaining model episodes; retain checkpoint and quality gates.'}
        # Preserve a reviewable copy of the external orchestration code per run.
        (folder / 'launcher.py.txt').write_bytes(Path(__file__).read_bytes())
        command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--root', str(root), '--run-id', run_id]
        options = {'cwd': str(ROOT), 'stdin': subprocess.DEVNULL, 'close_fds': True}
        if os.name == 'nt':
            options['creationflags'] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            options['startupinfo'] = subprocess.STARTUPINFO()
            options['startupinfo'].dwFlags |= subprocess.STARTF_USESHOWWINDOW
            options['startupinfo'].wShowWindow = 0
        else:
            options['start_new_session'] = True
        with log_path.open('ab', buffering=0) as log:
            child = subprocess.Popen(command, stdout=log, stderr=log, **options)
        record['pid'] = child.pid
        save(record['record'], record)
        save(active, record)
    return record


def worker(root, run_id):
    lock = StudyLock(root)
    for attempt in range(100):
        try:
            lock.__enter__()
            break
        except StudyBusy:
            if attempt == 99:
                raise
            time.sleep(0.1)
    record = None
    thread = None
    stop = threading.Event()
    started = time.monotonic()
    try:
        record = read(root / 'active-run.json')
        if record['run_id'] != run_id or record['pid'] != os.getpid():
            raise ValueError('Worker does not own active reservation')
        if sha(__file__) != record['launcher_sha256']:
            raise ValueError('External orchestration source changed after launch')
        contract = verify(root)
        verify_runtime(root, contract)
        record.update(status='running', worker_started_at=now())

        def update():
            record['heartbeat_at'] = now()
            record['progress'] = progress(root, contract['config'])
            save(record['record'], record)
            save(root / 'active-run.json', record)
            write_handoff(root, record, record['progress'])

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
            train_to_completion(root)
            outcome['status'] = 'complete'
        except BaseException as exc:
            outcome.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            traceback.print_exc()
        finally:
            stop.set()
            thread.join()
            record.update(outcome, finished_at=now(), wall_s=time.monotonic() - started)
            update()
        return int(record['status'] == 'failed')
    except BaseException as exc:
        stop.set()
        if thread:
            thread.join()
        if record and record.get('run_id') == run_id and record.get('pid') == os.getpid():
            record.update(status='failed', error=f'{type(exc).__name__}: {exc}', finished_at=now())
            save(record['record'], record)
            save(root / 'active-run.json', record)
        raise
    finally:
        lock.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'status', 'worker'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'worker':
        return worker(root, args.run_id)
    try:
        result = start(root) if args.command == 'start' else snapshot(root)
    except StudyBusy as exc:
        print({'status': 'already_running', 'message': str(exc)})
        return 2
    import json
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
