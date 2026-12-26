"""No cluster or model calls. All mutations are confined to the temporary fixture."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from deploy_checks import EXECUTABLES, adapt_launchers, check_destination, ensure_executable


class Preparation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.bench = self.root / 'bench'
        self.bench.mkdir()
        self.tasks = ('qasper', 'musique', 'multihop_rag', 'pubmedqa',
                      'nq_open', 'hotpotqa', 'fever', 'webqsp')

    def test_guard_before_copy(self):
        check_destination(self.root)
        for name in ['jobs/protocol-manifest.json', 'jobs/continuation-owner.json',
                     'bench/runs/qasper/task/.deadline', 'bench/hidden/multireader/previous']:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self.assertRaises(RuntimeError):
                check_destination(self.root)
            path.unlink()
        check_destination(self.root)

    def test_previous_output_link(self):
        old = self.root / 'other'
        old.mkdir()
        (self.bench / 'hidden').symlink_to(old, target_is_directory=True)
        with self.assertRaises(RuntimeError):
            check_destination(self.root)
        self.assertEqual(list(old.iterdir()), [])

    @unittest.skipIf(os.name != 'posix', 'POSIX mode bits')
    def test_launcher_permissions(self):
        for name in EXECUTABLES:
            p = self.bench / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch(mode=0o600)
        ensure_executable(self.bench)
        for name in EXECUTABLES:
            self.assertEqual((self.bench / name).stat().st_mode & 0o777, 0o700)
        os.link(p, self.root / 'alias')
        with self.assertRaises(RuntimeError):
            ensure_executable(self.bench)

    def test_launchers_can_be_prepared_twice(self):
        job, worker, provider = (self.root / x for x in ('job.sh','run_worker.py','provider.py'))
        job.write_text('case "$task" in pubmedqa|nq_open|hotpotqa|fever|webqsp) ;; esac\n'
                       'case "$task" in pubmedqa) port_base=26000;; esac\n')
        provider.write_text("TASKS=('pubmedqa', 'nq_open', 'hotpotqa', 'fever', 'webqsp')\n")
        worker.write_text("assert task in ('pubmedqa','nq_open','hotpotqa','fever','webqsp')\n"
                          "if True:\n    assert os.environ.get('SLURM_STEP_ID','').isdigit()\n")
        adapt_launchers(self.root, self.tasks)
        expected = [p.read_bytes() for p in (job, worker, provider)]
        adapt_launchers(self.root, self.tasks)
        self.assertEqual(expected, [p.read_bytes() for p in (job, worker, provider)])
        self.assertEqual(worker.read_text().count('PARALLEL_TASK_END_EPOCH'), 1)
        self.assertEqual(job.read_text().count('qasper|'), 1)
        self.assertEqual(job.read_text().count('qasper)'), 1)
        for slurm, result in [('0', '240000'), ('', '240000'), ('245760','245760')]:
            with patch.dict(os.environ, {'SLURM_MEM_PER_NODE':slurm, 'SLURM_STEP_ID':'1'}):
                exec(worker.read_text(), {'task':'qasper','os':os})
                self.assertEqual(os.environ['ABC_RAM_MB'], result)


if __name__ == '__main__':
    unittest.main()
