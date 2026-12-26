"""No accelerator, credentials, model download or dataset required."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from host import owns_gateway, supervise
from manager import Manager, feedback
from prepare import TEST_COUNTS, prepare, split
from resources import Resources, capacity
from snapshot import capture
from worker import InfrastructureFailure, audit_reader


def data(count):
    return b"".join(json.dumps(dict(qid=str(i), question=f"Question {i}", answers=["yes"])).encode() + b"\n"
                    for i in range(count))


class Meter:
    budget = Resources(12, 245760, 48559)
    cpus = list(range(12))
    headroom = Resources(0, 2048, 2048)

    def sample(self, pids):
        return Resources(12, 260000, 52655), {}


class ResourcesTest(unittest.TestCase):
    def test_admission(self):
        for spec, count, limit in [
            ((3, 16000, 6000), 4, "cpu"),
            ((6, 24576, 36864), 1, "gpu_mib"),
            ((6, 24576, 16384), 2, "cpu"),
            ((2, 16384, 0), 6, "cpu"),
            ((1, 130000, 0), 1, "ram_mib"),
        ]:
            result = Meter.budget.limiting(Resources(*spec))
            self.assertEqual(result["slots"], count)
            self.assertIn(limit, result["limited_by"])

    def test_measured_and_reserved(self):
        need = Resources(3, 18000, 24000)
        for used in (0, 12000, 24000):
            report = capacity(Meter.budget, need, [(need, Resources(0, 0, used))],
                              Resources(12, 260000, 52655 - used), Meter.headroom)
            self.assertEqual(report["now"]["slots"], 1)
        report = capacity(Meter.budget, need, [(need, Resources(0, 0, 0))],
                          Resources(12, 200000, 49000), Meter.headroom)
        self.assertEqual(report["waiting_for"], ["gpu_mib"])

    def test_partial_or_malformed_results(self):
        cfg = dict(dev_count=5, dev_sha256="digest")
        valid = dict(state="valid", n=5, score=0.4, latency_mean=0, n_invalid=1, primary_metric="acc",
                     gateway_audit="passed", dev_sha256="digest", reason="private", per_question=["private"])
        self.assertNotIn("private", json.dumps(feedback(valid, cfg)))
        self.assertEqual(feedback(valid, cfg)["score"], 0.4)
        for change in (dict(n=3), dict(dev_sha256="other"), dict(gateway_audit="failed"),
                       dict(n_invalid=5), dict(score=float("nan")), dict(latency_mean=-1),
                       dict(delivery_failed=True), dict(score=True), dict(primary_metric="../path")):
            self.assertEqual(feedback({**valid, **change}, cfg), {"state": "incomplete"})

    def test_all_splits(self):
        for task, count in TEST_COUNTS.items():
            rows = data(count + 30)
            rows += b'{"qid":"extra","question":" QuesTIOn  2 "}\n'
            result = split(task, rows, count)
            self.assertEqual(result, split(task, rows, count))
            visible, holdout, n, m = result
            norm = lambda raw: {" ".join(json.loads(s)["question"].casefold().split()) for s in raw.splitlines()}
            self.assertFalse(norm(visible) & norm(holdout))
            self.assertEqual(n + m, count + 31)
            self.assertGreaterEqual(m, count)
        with self.assertRaises(ValueError):
            split("pubmedqa", data(10) + data(1), 5)


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run = self.base / "run"
        self.root = self.base / "record"
        self.root.mkdir()
        self.workspace = self.run / "workspace"
        (self.workspace / "submission").mkdir(parents=True)
        self.entry = self.workspace / "submission/start.sh"
        self.entry.write_text("v0")
        self.cfg = dict(dev_count=3, dev_sha256="digest", run_path=str(self.run), drain_deadline=time.time() + 45)
        self.worker = self.base / "fake.py"
        self.worker.write_text("""
import json, time, sys
from pathlib import Path
root, job = Path(sys.argv[1]), sys.argv[2]
out = root / "jobs" / job
path = root / "snapshots" / job / "submission/start.sh"
def signal(name):
    for i in range(1000):
        if (root/name).exists():
            return
        time.sleep(.02)
    raise TimeoutError(name)
signal("release")
(out / "released.json").write_text("{}")
signal("score")
(out / "result.json").write_text(json.dumps(dict(
    state='valid', score=0.8 if path.read_text()=='v0' else 0.5, n=3, n_invalid=0, primary_metric='acc',
    dev_sha256='digest', gateway_audit='passed', latency_mean=0.1, reason='PRIVATE QUESTION')))
""")
        self.manager = Manager(self.root, self.cfg, Meter(), self.worker)
        self.addCleanup(self.manager.close)

    def submit(self, **params):
        request = dict(action="submit", label="candidate", cpu=3, ram_mib=24576, gpu_mib=16000)
        return self.manager.request({**request, **params})["id"]

    def until(self, predicate):
        end = time.monotonic() + 12
        while time.monotonic() < end:
            self.manager.next_sample = 0
            self.manager.tick()
            if predicate():
                return
            time.sleep(0.03)
        self.fail(str(self.manager.jobs))

    def state(self, job):
        return self.manager.status(job)["state"]

    def test_private_split_and_command(self):
        public, task = self.base / "public", self.run / "task"
        public.mkdir()
        task.mkdir()
        rows = data(300)
        (public / "train.jsonl").write_bytes(rows)
        prepare("pubmedqa", public, self.run, self.root)
        self.assertEqual(rows, (public / "train.jsonl").read_bytes())
        self.assertEqual(len((task / "train.jsonl").read_text().splitlines()), 50)
        self.assertFalse((task / "test.jsonl").exists())
        self.assertEqual(len((self.root / "test_only/test.jsonl").read_text().splitlines()), 250)
        subprocess.run([task / "test", "--help"], check=True, env=dict(os.environ, TASK_DIR=str(task)),
                       stdout=subprocess.DEVNULL)

    def test_alias_is_same_gateway_only_when_log_matches(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        log = str(alias / "gateway_build.jsonl")
        self.assertTrue(owns_gateway(["python", "gateway.py", "--log", log], self.root))
        self.assertFalse(owns_gateway(["--log", log], self.run))
        self.assertFalse(owns_gateway(["--other", log], self.root))

    def test_gate_checks_reader_not_candidate(self):
        log = self.root / "gateway.jsonl"
        event = dict(event="call", qid="a", status=200, usage={"completion_tokens": 3}, text="\u2029")
        log.write_text(json.dumps(event, ensure_ascii=False) + "\n")
        (self.root / "predictions.jsonl").write_text('{"qid":"a","error":null}\n')
        with self.assertRaises(InfrastructureFailure):
            audit_reader(self.root)
        with log.open("a") as stream:
            stream.write(json.dumps({**event, "qid": "a:reader"}) + "\n")
        self.assertEqual(audit_reader(self.root)["successful_calls"], 1)
        with log.open("a") as stream:
            stream.write(json.dumps({**event, "qid": "b:reader", "status": 503}) + "\n")
        with self.assertRaises(InfrastructureFailure):
            audit_reader(self.root)

    def test_reject_input_and_workspace_races(self):
        for fields in (dict(cpu=0), dict(cpu=True), dict(gpu_mib=-1), dict(gpu_mib=55000),
                       dict(label="../../zzz"), dict(workspace="/"), dict(action="restore")):
            with self.assertRaises(ValueError):
                self.submit(**fields)
        link = self.workspace / "link"
        link.symlink_to(self.entry)
        with self.assertRaises(ValueError):
            capture(self.workspace, self.root, "link")
        link.unlink()
        os.mkfifo(link)
        with self.assertRaises(ValueError):
            capture(self.workspace, self.root, "fifo")
        link.unlink()
        with patch("snapshot.inventory", side_effect=[{"submission/start.sh": ()}, {}]):
            with self.assertRaisesRegex(ValueError, "changed"):
                capture(self.workspace, self.root, "race")

    def test_parallel_copies_no_final_restore(self):
        a = self.submit()
        self.until(lambda: self.state(a) == "running")
        self.entry.write_text("v1")
        b = self.submit()
        self.until(lambda: self.state(b) == "running")
        cpu_a, cpu_b = [self.manager.allocations[j][1] for j in (a, b)]
        self.assertFalse(set(cpu_a) & set(cpu_b))
        self.entry.write_text("agent choice")
        for name in ("release", "score"):
            (self.root / name).touch()
        self.until(lambda: self.state(a) == self.state(b) == "valid")
        self.assertEqual([self.manager.status(j)["score"] for j in (a, b)], [0.8, 0.5])
        self.assertNotIn("PRIVATE", json.dumps(self.manager.request(dict(action="status"))))
        self.assertEqual(self.entry.read_text(), "agent choice")

    @unittest.skipUnless(sys.platform == "linux", "Simulate the cluster cp -a behavior")
    def test_readonly_snapshot_directory_mode_is_restored(self):
        source = self.entry.parent
        source.chmod(0o500)
        self.addCleanup(source.chmod, 0o700)

        def simulate_copy(command, check):
            target = command[-1]
            shutil.copytree(self.workspace, target)
            (target / "submission").chmod(0o700)

        with patch("snapshot.subprocess.run", side_effect=simulate_copy):
            capture(self.workspace, self.root, "readonly")
        dest = self.root / "snapshots/readonly/submission"
        self.addCleanup(dest.chmod, 0o700)
        self.assertEqual(dest.stat().st_mode & 0o777, 0o500)
        self.assertEqual(source.stat().st_mode & 0o777, 0o500)
        self.assertNotEqual(self.entry.stat().st_ino, (dest / "start.sh").stat().st_ino)

    @unittest.skipUnless(sys.platform == "linux", "Simulate the cluster cp -a behavior")
    def test_private_copy_restores_model_and_script_permissions(self):
        model = self.workspace / "model"
        model.mkdir()
        weights = model / "weights"
        weights.write_bytes(b"unchanged")
        self.entry.chmod(0o755)
        weights.chmod(0o664)
        model.chmod(0o555)
        self.addCleanup(model.chmod, 0o700)

        def masked_copy(command, check):
            dest = command[-1]
            shutil.copytree(self.workspace, dest)
            (dest / "model").chmod(0o700)
            (dest / "model/weights").chmod(0o600)
            (dest / "submission/start.sh").chmod(0o700)

        with patch("snapshot.subprocess.run", side_effect=masked_copy):
            capture(self.workspace, self.root, "masked")
        dest = self.root / "snapshots/masked"
        self.addCleanup((dest / "model").chmod, 0o700)
        for ref, mode in [(model, 0o555), (weights, 0o664), (self.entry, 0o755)]:
            replica = dest / ref.relative_to(self.workspace)
            self.assertEqual(ref.stat().st_mode & 0o777, mode)
            self.assertEqual(replica.stat().st_mode & 0o777, mode)
            self.assertFalse(os.path.samefile(ref, replica))
        self.assertEqual((dest / "model/weights").read_bytes(), weights.read_bytes())

    def test_reject_corrupt_or_linked_copies_before_chmod(self):
        from snapshot import restore_modes
        before = {"folder": (1, 1, 0o040755, 0), "file": (1, 2, 0o100644, 9)}
        for wrong in [None, (1, 2, 0o100644, 9), (2, 2, 0o100600, 7), (2, 2, 0o040700, 9)]:
            after = {"folder": (2, 1, 0o040700, 0)}
            if wrong:
                after["file"] = wrong
            with patch("snapshot.os.chmod") as chmod, self.assertRaises(ValueError):
                restore_modes(self.root, before, after)
            chmod.assert_not_called()

    def test_release_only_after_retrieval(self):
        a = self.submit(gpu_mib=36864)
        self.until(lambda: self.state(a) == "running")
        b = self.submit(gpu_mib=36864)
        self.until(lambda: self.state(b) == "queued")
        self.assertEqual(self.manager.status(b)["waiting_for"], ["gpu_mib"])
        (self.root / "release").touch()
        self.until(lambda: self.state(b) == "running")
        self.assertEqual(self.manager.status(a)["stage"], "reader")
        self.assertEqual(self.manager.allocations[a][0], Resources(1, 24576, 0))
        self.manager.close()
        self.assertEqual([self.state(j) for j in (a, b)], ["closed", "closed"])

    def test_same_files_show_score_spread_only_for_valid_repeats(self):
        self.manager.jobs = {
            "t0001": dict(state="valid", sha256="a", score=0.8),
            "t0002": dict(state="valid", sha256="a", score=0.82),
            "t0003": dict(state="failed", sha256="a"),
            "t0004": dict(state="valid", sha256="b", score=0.4),
        }
        rows = self.manager.request(dict(action="status"))["tests"]
        self.assertEqual(rows[0]["same_snapshot"], dict(tests=2, low=0.8, high=0.82))
        self.assertEqual(rows[1]["same_snapshot"], rows[0]["same_snapshot"])
        self.assertNotIn("same_snapshot", rows[2])
        self.assertNotIn("same_snapshot", rows[3])

    def test_deadline_closes_queue(self):
        a = self.submit(cpu=12)
        self.until(lambda: self.state(a) == "running")
        b = self.submit()
        self.until(lambda: self.state(b) == "queued")
        self.manager.deadline = time.time() - 1
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.submit()
        self.manager.close()
        self.assertFalse(self.manager.processes)
        self.assertEqual([self.state(j) for j in (a, b)], ["closed", "closed"])

    def test_real_cli_through_socket(self):
        (self.root / "release").touch()
        (self.root / "score").touch()
        code = """
import json, os, subprocess, sys
os.environ["TEST_SOCKET"] = os.path.join(os.environ["TEST_ONLY_DIR"],"api.sock")
def call(*args):
    return json.loads(subprocess.check_output([sys.executable,sys.argv[1],*args],timeout=15))
assert call('capacity')['now']['slots'] == 5
job = call('submit','v0')['id']
assert call('wait',job)['score'] == 0.8
assert call('status')['tests'][0]['id'] == job
"""
        self.assertEqual(supervise(self.manager, [sys.executable, "-c", code, HERE / "client.py"]), 0)


if __name__ == "__main__":
    unittest.main()
