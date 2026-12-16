"""Execution-only override must not reset models or claim partial training complete."""
import importlib.util
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nchu_m7_continuous import train_to_completion, start
from nchu_m7_lock import StudyBusy, StudyLock


@unittest.skipUnless(importlib.util.find_spec('stable_baselines3'), 'Optional M4 dependencies not installed')
class ContinuousTests(unittest.TestCase):
    def test_unlimited_execution_uses_existing_api_without_resetting_budget(self):
        with patch('nchu_m4.run_training', return_value={'rows':[{'episodes':30,'target':30}]}) as run:
            train_to_completion(Path('existing-study'))
            self.assertEqual(run.call_args.args[0], Path('existing-study'))
            self.assertTrue(math.isinf(run.call_args.args[1]))
        with patch('nchu_m4.run_training', return_value={'rows':[{'episodes':8,'target':30}]}):
            with self.assertRaisesRegex(RuntimeError, 'before every'):
                train_to_completion(Path('existing-study'))

    def test_start_retains_contract_and_records_unlimited_override(self):
        import os
        from nchu_m4_data import prepare, verify
        with TemporaryDirectory() as temporary:
            root=Path(temporary)/'study'
            before=prepare(root)
            with patch('nchu_m7_continuous.verify_runtime'), patch('nchu_m7_continuous.subprocess.Popen') as popen:
                popen.return_value.pid=os.getpid()
                record=start(root)
                self.assertIsNone(record['budget_minutes'])
                self.assertEqual(record['execution_mode'],'continuous_until_all_models_complete')
                self.assertEqual(record['contract_sha256'],before['contract_sha256'])
                self.assertEqual(verify(root)['contract_sha256'],before['contract_sha256'])
                with self.assertRaises(StudyBusy):
                    start(root)
                self.assertEqual(popen.call_count,1)
            self.assertFalse((root/'models').exists())
            with StudyLock(root), self.assertRaises(StudyBusy):
                start(root)


if __name__=='__main__':
    unittest.main()
