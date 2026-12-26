import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest

from forest import Forest
from version_queue import fits


class SealedForestTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        test = self.base / 'test.jsonl'
        test.write_text('{"qid":"hidden","question":"secret","answer":"secret"}\n')
        self.config = dict(branches_path=str(self.base / 'branches'),
                           control_socket=str(self.base / 'control/api.sock'),
                           development_deadline=time.time() + 60,
                           validation_cpu_budget=300, validation_ram_mb_budget=10000,
                           validation_gpu_mb_budget=10000, ram_headroom_mb=0, gpu_headroom_mb=0,
                           test_path=str(test), test_count=1,
                           test_sha256=hashlib.sha256(test.read_bytes()).hexdigest())
        self.forest = Forest.initialize(self.base / 'state', self.config)
        self.branch = self.forest.fork()['branch']
        submission = self.forest.branches / self.branch / 'submission'
        submission.mkdir()
        (submission / 'start.sh').write_text('#!/bin/bash\nexit 0\n')

    def tearDown(self):
        self.forest.db.close()
        for path in self.base.rglob('*'):
            path.chmod(path.stat().st_mode | 0o200)
        self.temporary.cleanup()

    def test_sealed_validation_and_historical_parent(self):
        accepted = self.forest.enqueue('validate', self.branch, 1, 1, 0)
        self.assertNotIn('questions', accepted)
        child = self.forest.fork(accepted['snapshot'])
        self.assertTrue((Path(child['workspace']) / 'submission/start.sh').exists())
        self.assertFalse((Path(child['workspace']) / 'test.jsonl').exists())

    def test_cannot_choose_a_test_subset(self):
        with self.assertRaises(ValueError):
            self.forest.enqueue('validate', self.branch, 1, 1, 0, maximum=1)

    def test_early_finish_can_select_completed_work(self):
        accepted = self.forest.enqueue('validate', self.branch, 1, 1, 0)
        result = dict(score=.5, latency_mean=1, n=1, questions_sha256=self.config['test_sha256'],
                      gateway_audit='passed', completed_at=time.time())
        self.forest.db.execute('UPDATE jobs SET state=?, result=? WHERE id=?',
                               ('valid', json.dumps(result), accepted['job']))
        self.forest.close('agent_finished_early')
        self.assertEqual(self.forest.selection(), accepted['snapshot'])
        with self.assertRaises(ValueError):
            self.forest.fork()

    def test_no_fixed_concurrency_limit(self):
        active = [dict(cpu=1, ram_mb=1, gpu_mb=0) for _ in range(129)]
        self.assertTrue(fits(dict(cpu=1, ram_mb=1, gpu_mb=0), active, self.config,
                             dict(cpu=300, ram_mb=10000, gpu_mb=10000)))


if __name__ == '__main__':
    unittest.main()
