"""Real cross-process lock checks and worker lifecycle tests; never train traffic policies."""
import json
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from nchu_m7_lock import StudyBusy, StudyLock
from nchu_m7 import pid_alive, save, snapshot, start, worker


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Optional M4 dependencies not installed")
class BackgroundTests(unittest.TestCase):
    def test_lock_blocks_other_process_and_recovers_after_owner_death(self):
        with TemporaryDirectory() as temporary:
            child_code = "import sys,time; sys.path.insert(0,sys.argv[1]); from nchu_m7_lock import StudyLock; lock=StudyLock(sys.argv[2]); lock.__enter__(); print('locked',flush=True); time.sleep(30)"
            child = subprocess.Popen([sys.executable, "-u", "-c", child_code, str(SCRIPTS), temporary], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), "locked")
                self.assertTrue(pid_alive(child.pid))
                with self.assertRaises(StudyBusy):
                    with StudyLock(temporary):
                        pass
            finally:
                child.terminate()
                child.communicate(timeout=10)
            self.assertFalse(pid_alive(child.pid))
            self.assertTrue((Path(temporary) / "runner.lock").exists())
            with StudyLock(temporary):
                pass  # Stale file is harmless; lock ownership is an OS property.

    def test_worker_publishes_progress_and_releases_lock_on_failure(self):
        from nchu_m4_data import prepare
        for failure in (False, True):
            with self.subTest(failure=failure), TemporaryDirectory() as temporary:
                root = Path(temporary) / "study"
                contract = prepare(root)
                run = root / "batches/test"
                run.mkdir(parents=True)
                record = {"run_id": "test", "pid": os.getpid(), "status": "starting", "started_at": "test",
                          "contract_sha256": contract["contract_sha256"], "record": str(run / "run.json"), "log": str(run / "worker.log")}
                save(root / "active-run.json", record)
                with patch("nchu_m7.LIVE", root / "handoff.md"), patch("nchu_m4.run_training") as train:
                    if failure:
                        train.side_effect = RuntimeError("synthetic failure")
                    else:
                        train.return_value = {"rows": [{"episodes": 0, "target": 30}]}
                    self.assertEqual(worker(root, "test"), int(failure))
                current = snapshot(root)
                self.assertFalse(current["lock_held"])
                self.assertEqual(current["observed_status"], "failed" if failure else "paused")
                self.assertIn("55 分鐘", (root / "handoff.md").read_text(encoding="utf-8"))
                self.assertEqual(len(current["progress"]), 8)
                self.assertFalse((root / "models").exists())
                if failure:
                    with self.assertRaisesRegex(ValueError, "Previous batch failed"):
                        start(root)

    def test_start_uses_detached_process_and_guards_startup_reservation(self):
        from nchu_m4_data import prepare
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "study"
            prepare(root)
            with patch("nchu_m7.verify_runtime"), patch("nchu_m7.subprocess.Popen") as popen:
                popen.return_value.pid = os.getpid()
                record = start(root)
                self.assertEqual(record["budget_minutes"], 55)
                kwargs = popen.call_args.kwargs
                self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                if os.name == "nt":
                    self.assertTrue(kwargs["creationflags"] & subprocess.DETACHED_PROCESS)
                    self.assertEqual(kwargs["startupinfo"].wShowWindow, 0)
                else:
                    self.assertTrue(kwargs["start_new_session"])
                with self.assertRaises(StudyBusy):
                    start(root)
                self.assertEqual(popen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
