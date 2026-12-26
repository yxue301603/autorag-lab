import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sealed_checks as checks
import version_queue as queue
from test_contract import best_test_job
from version_queue import atomic_json


class Release(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.bench = Path(__file__).resolve().parents[1] / "bench"
        self.dir = self.base / 'jobs/j'
        self.dir.mkdir(parents=True)
        self.corpus = self.base / 'corpus'
        self.corpus.mkdir()
        self.q = self.base / 'test.jsonl'
        def lines(path, rows):
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.lines = lines
        lines(self.corpus / 'corpus.jsonl', [
            dict(doc_id='A', title='Book', text='Paris'),
            dict(doc_id='B', title='Other', text='Rome')])
        lines(self.q, [dict(qid=j, meta=dict(doc_id='A')) for j in '123'])
        lines(self.dir / 'evidence.jsonl', [
            dict(qid=j, error=None, over_budget=False, passages=[dict(doc_id=d,title=t,text=x)])
            for j,d,t,x in [('1','A','Book','Paris'), ('2','B','Other','Rome'), ('3','A','Book','Berlin')]])
        lines(self.dir / 'predictions.jsonl', [dict(qid=i) for i in '123'])
        atomic_json(self.dir / 'predictions.jsonl.summary.json',dict(delivery_failed=False,n=3))
        atomic_json(self.dir / 'scores.json',dict(n=3,n_invalid=0,primary_metric='f1',
                    per_question=[dict(qid=i,valid=True,f1=1.0) for i in '123']))
        atomic_json(self.dir / 'gateway_platform_audit.json',dict(passed=True,successful_calls=3))

    def test_scoped_and_raw(self):
        orig=(self.dir/'evidence.jsonl').read_bytes()
        checks.prepare(self.bench,'qasper',self.corpus,self.q,self.dir)
        rows=list(checks.json_lines(self.dir/'reader-input.jsonl'))
        self.assertEqual([r['error'] for r in rows],[None,'wrong_document','evidence_not_from_corpus'])
        self.assertEqual(orig,(self.dir/'evidence.jsonl').read_bytes())

    def test_unscoped(self):
        checks.prepare(self.bench,'musique',self.corpus,self.q,self.dir)
        rows=list(checks.json_lines(self.dir/'reader-input.jsonl'))
        self.assertEqual([r['error'] for r in rows],[None,None,'evidence_not_from_corpus'])

    def test_delivery_failure(self):
        atomic_json(self.dir/'predictions.jsonl.summary.json',dict(delivery_failed=True,n=3))
        with self.assertRaises(ValueError):
            checks.prepare(self.bench,'qasper',self.corpus,self.q,self.dir)

    def test_missing_duplicate_foreign(self):
        for keys in ('12','1123','124'):
            with self.assertRaises(ValueError):
                checks.require_coverage([dict(qid=x) for x in keys],set('123'))

    def test_empty_or_anomalous(self):
        for inv,calls in ((3,3),(0,0)):
            with self.assertRaises(ValueError):
                checks.check_health(self.dir, set('123'), dict(n=3,n_invalid=inv),
                                    dict(passed=True,successful_calls=calls))

    def test_legacy_ranking_with_fixed_denominator(self):
        cfg=dict(upstream_root=self.bench,test_path=self.q,test_count=3,corpus_dir=self.corpus,
                 task='qasper',test_sha256=hashlib.sha256(self.q.read_bytes()).hexdigest())
        job=dict(id='j',kind='validate',state='valid',result=json.dumps(dict(score=1.0)))
        ranked=checks.legacy_candidates(SimpleNamespace(config=cfg,root=self.base),[job])
        self.assertEqual(json.loads(ranked[0]['result'])['score'],1/3)
        self.assertEqual(json.loads(job['result'])['score'],1.0)

    def test_unchanged_score_preserves_tie(self):
        cfg=dict(upstream_root=self.bench,test_path=self.q,test_count=3,corpus_dir=self.corpus,
                 task='qasper',test_sha256=hashlib.sha256(self.q.read_bytes()).hexdigest())
        sample=dict(doc_id='A',title='Book',text='Paris')
        self.lines(self.dir/'evidence.jsonl', [dict(qid=i, passages=[sample]) for i in '123'])
        close_to_one=0.9999999999999999
        job=dict(id='j',kind='validate',state='valid',result=json.dumps(dict(score=close_to_one)))
        ranked=checks.legacy_candidates(SimpleNamespace(config=cfg,root=self.base),[job])
        self.assertEqual(json.loads(ranked[0]['result'])['score'],close_to_one)

    def test_all_invalid_not_eligible(self):
        res=dict(n_invalid=3,n=3,delivery_failed=False,gateway_audit='passed',
                 questions_sha256='x',latency_mean=1,score=0,completed_at=1)
        with self.assertRaises(RuntimeError):
            best_test_job([dict(kind='validate',state='valid',id='j',result=json.dumps(res))],3,'x')

    def test_physical_and_booking_limits(self):
        cfg=dict(validation_cpu_budget=8,validation_ram_mb_budget=10000,validation_gpu_mb_budget=10000,
                 ram_headroom_mb=2048,gpu_headroom_mb=2048,gpu_uuid='test')
        row=dict(cpu=2,ram_mb=10000,gpu_mb=10000)
        with patch.object(Path,'read_text',return_value='MemAvailable: 13000000 kB'), \
             patch.object(queue.subprocess,'check_output',return_value='14096'):
            free=queue.available_resources(cfg)
        self.assertTrue(queue.fits(row,[],cfg,free))
        self.assertFalse(queue.fits(row,[row],cfg,free))
        self.assertFalse(queue.fits(row,[],cfg,dict(free,gpu_mb=11000)))
        self.assertTrue(queue.fits(dict(row,gpu_mb=0),[],cfg,dict(free,gpu_mb=0)))

    def test_symlink_is_specific_and_rejected(self):
        (self.dir/'link').symlink_to(self.q)
        with self.assertRaises(queue.SnapshotSymlinkError):
            queue.manifest(self.dir)

    def test_shutdown_waits_for_inflight_admission(self):
        import threading
        import time
        import controller
        from forest import Forest
        future = time.time() + 120
        cfg = dict(branches_path=str(self.base / 'branches'), control_socket=str(self.base / 'api.sock'),
                   drain_deadline=future+60, development_deadline=future,
                   validation_cpu_budget=4, validation_ram_mb_budget=10000,
                   validation_gpu_mb_budget=10000, test_path=str(self.q), test_count=3,
                   test_sha256=hashlib.sha256(self.q.read_bytes()).hexdigest())
        db = Forest.initialize(self.base / 'queue', cfg)
        self.addCleanup(db.db.close)
        branch = db.fork()
        sub = Path(branch['workspace'])/'submission'
        sub.mkdir()
        (sub/'start.sh').write_text('true')
        reached = threading.Event()
        failures = []
        def schedule():
            try:
                controller.serve(db.root)
            except Exception as exc:
                failures.append(exc)
        closed = threading.Event()
        observed = threading.Event()
        def finished(row, *args):
            observed.set()
            return False
        def heartbeat(*args):
            reached.set()
        with patch.object(controller,'time',SimpleNamespace(time=lambda:future+1,sleep=lambda n: time.sleep(0.01))), \
             patch.object(controller,'api',return_value=SimpleNamespace(shutdown=closed.set,server_close=lambda:None)), \
             patch.object(controller,'available_resources',return_value={}), \
             patch.object(controller,'fits',side_effect=finished), \
             patch.object(controller,'atomic_json',side_effect=heartbeat):
            # Force the admission to span the scheduler's final empty read.
            with db.transaction():
                db.db.execute("INSERT INTO jobs (id,kind,branch,state) VALUES ('j','validate',?,'queued')",
                              (branch['branch'],))
                t = threading.Thread(target=schedule,daemon=True)
                t.start()
                self.assertTrue(reached.wait(3))
                self.assertFalse(closed.wait(.1))
            seen = observed.wait(3)
            with db.transaction():
                db.db.execute("UPDATE jobs SET state='incomplete' WHERE id='j'")
            t.join(4)
            self.assertEqual(failures,[])
            self.assertTrue(seen)
            self.assertTrue(closed.is_set())
