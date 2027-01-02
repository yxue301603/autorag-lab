"""Paired comparisons, shortlist and sandbox verification, using synthetic files only."""
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import client
from client import workspace_digest
from host import supervise
from manager import Manager
from paired import Comparisons, MODEL, shortlist, summary
from prepare import prepare, TEST_COUNTS
from snapshot import capture
from test_api import Meter, data


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "private"
        self.root.mkdir()
        self.ws = self.base / "workspace"
        (self.ws / "submission").mkdir(parents=True)
        self.entry = self.ws / "submission/start.sh"
        self.entry.write_text("v0")
        self.public = self.base / "public"
        self.public.mkdir()
        self.ids = ["private-" + str(i) for i in range(4)]
        self.rows = [dict(qid=q, meta=dict(doc_id="doc-" + str(i // 2))) for i, q in enumerate(self.ids)]
        file = self.root / "test.jsonl"
        write_rows(file, self.rows)
        self.cfg = dict(task="qasper", dev_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                        dual=True, paired=True, dev_count=4, run_path=str(self.base), drain_deadline=time.time() + 60)
        self.m = Manager(self.root, self.cfg, Meter())
        self.addCleanup(self.m.close)
        self.pair = dict(action="compare", reference="t0001", candidate="t0002")
        self.add("t0001", [0, 0, 0, 1], [1, 1, 0, 0], "a")
        self.add("t0002", [1, 1, 0, 1], [1, 0, 0, 0], "b")

    def add(self, name, strong, weak, snapshot):
        path = self.m.folder(name)
        path.mkdir()
        for file, values in [("scores.json", strong), ("auxiliary_scores.json", weak)]:
            rows = [dict(qid=q, valid=True, f1=v) for q, v in zip(self.ids, values)]
            obj = dict(task="qasper", n=len(rows), primary_metric="f1", n_invalid=0,
                       primary=statistics.fmean(values), per_question=rows[::-1])
            if file.startswith("auxiliary"):
                obj.update(model=MODEL, question_sha256=self.cfg["dev_sha256"])
            (path / file).write_text(json.dumps(obj))
        write_rows(path / "auxiliary_predictions.jsonl",
                   [dict(qid=q, request_sha256="c" * 64, answer="private-text") for q in self.ids])
        a, b = statistics.fmean(strong), statistics.fmean(weak)
        self.m.jobs[name] = dict(id=name, label=name, state="valid", sha256=snapshot,
                                 primary_metric="f1", score=a, weak_score=b, mean_score=(a + b) / 2,
                                 n_invalid=0, weak_n_invalid=0)

    def test_paired_covariance_and_cluster_weight(self):
        result = self.m.request(self.pair)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["unit"], "document")
        self.assertEqual(result["score"]["delta"], .5)
        self.assertEqual(result["score"]["se"], .5)
        self.assertEqual(result["weak_score"]["delta"], -.25)
        self.assertEqual(result["mean_score"]["delta"], .125)
        self.assertEqual(result["mean_score"]["se"], .125)
        self.assertTrue(result["mean_interval_includes_zero"])
        self.assertTrue(result["opposite_directions"])
        self.assertTrue(result["identical_inputs"])
        self.assertFalse(result["same_snapshot"])
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("private", (self.root / "comparisons.jsonl").read_text())
        reverse = self.m.request(dict(action="compare", reference="t0002", candidate="t0001"))
        self.assertEqual(reverse["mean_score"]["delta"], -.125)
        self.assertEqual(reverse["mean_score"]["se"], .125)
        x = summary([0] * 4, [1, 1, 0, 0], self.ids)
        self.assertAlmostEqual(x["se"], statistics.stdev([1, 1, 0, 0]) / 2)
        with self.assertRaises(ValueError):
            summary([0, 1], [1, 1], ["doc", "doc"])

    def test_inputs_aligned_even_if_permuted_or_partly_absent(self):
        path = self.m.folder("t0002") / "auxiliary_predictions.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["request_sha256"] = "d" * 64
        rows[1].pop("request_sha256")
        write_rows(path, rows[::-1])
        result = self.m.request(self.pair)
        self.assertEqual((result["comparable_inputs"], result["changed_inputs"]), (3, 1))
        self.assertFalse(result["identical_inputs"])
        rows[0]["request_sha256"] = "c" * 64
        write_rows(path, rows)
        self.assertFalse(Comparisons(self.root, self.cfg).compute(self.m.jobs, "t0001", "t0002")["identical_inputs"])

    def test_snapshot_mean_tracks_shortlist_even_when_single_run_order_reverses(self):
        self.add("t0003", [1] * 4, [1] * 4, "a")
        self.add("t0004", [0] * 4, [0] * 4, "b")
        self.m.folder("t0005").mkdir()
        self.m.jobs["t0005"] = dict(state="running", sha256="b")
        self.m.jobs["t0006"] = dict(state="failed", sha256="a")
        self.assertGreater(self.m.request(self.pair)["mean_score"]["delta"], 0)
        merged = self.m.request(dict(self.pair, snapshot_mean=True))
        leaders = self.m.request(dict(action="shortlist"))["candidates"]
        self.assertEqual((merged["n"], merged["groups"]), (4, 2))
        self.assertEqual((merged["reference_repeats"], merged["candidate_repeats"]), (2, 2))
        self.assertEqual(merged["mean_score"]["delta"], -.4375)
        self.assertEqual(merged["mean_score"]["se"], .0625)
        for i, side in enumerate(("reference", "candidate")):
            for key in ("score", "weak_score", "mean_score"):
                self.assertEqual(merged[key][side], leaders[i][key])
        self.assertTrue(merged["identical_inputs"])
        self.assertNotIn("private", json.dumps(merged))
        event = json.loads((self.root / "comparisons.jsonl").read_text().splitlines()[-2])
        self.assertTrue(event["snapshot_mean"])
        self.assertEqual(event["reference_repeats"], 2)
        alt = self.m.request(dict(self.pair, reference="t0003", candidate="t0004", snapshot_mean=True))
        self.assertEqual(merged["mean_score"], alt["mean_score"])
        self.assertNotIn("snapshot_mean", self.m.request(self.pair))

    def test_snapshot_request_counts_exclude_missing_and_varying_repeats(self):
        self.add("t0003", [0] * 4, [0] * 4, "a")
        self.add("t0004", [1] * 4, [0] * 4, "b")
        for job, digests in [("t0001", "daec"), ("t0003", "dbcc"), ("t0004", "cc-c")]:
            write_rows(self.m.folder(job) / "auxiliary_predictions.jsonl",
                       [dict(qid=q, request_sha256=None if d == "-" else d * 64)
                        for q, d in zip(self.ids, digests)][::-1])
        got = self.m.request(dict(self.pair, snapshot_mean=True))
        self.assertEqual((got["comparable_inputs"], got["changed_inputs"]), (2, 1))
        self.assertEqual((got["varying_inputs"], got["missing_inputs"]), (1, 1))
        self.assertFalse(got["identical_inputs"])
        self.assertEqual(got["n"], 4)

    def test_new_repeat_updates_mean_and_unreadable_valid_repeat_is_not_dropped(self):
        q = dict(self.pair, snapshot_mean=True)
        self.assertEqual(self.m.request(q)["mean_score"], self.m.request(self.pair)["mean_score"])
        self.add("t0003", [1] * 4, [1] * 4, "a")
        self.assertEqual(self.m.request(q)["reference_repeats"], 2)
        self.add("t0004", [0] * 4, [1] * 4, "b")
        (self.m.folder("t0004") / "scores.json").write_text("private-invalid")
        with self.assertRaisesRegex(ValueError, "^comparison unavailable for these tests$"):
            self.m.request(q)
        self.assertEqual(self.m.request(self.pair)["mean_score"]["delta"], .125)

    def test_compare_rejects_ambiguous_snapshots_and_unknown_flags(self):
        self.add("t0003", [1] * 4, [1] * 4, "a")
        self.assertTrue(self.m.request(dict(self.pair, candidate="t0003"))["same_snapshot"])
        with self.assertRaisesRegex(ValueError, "distinct snapshots"):
            self.m.request(dict(self.pair, candidate="t0003", snapshot_mean=True))
        for mode in (None, "yes", 1, [], {}):
            with self.assertRaises(ValueError):
                self.m.request(dict(self.pair, snapshot_mean=mode))
        with self.assertRaises(ValueError):
            self.m.request(dict(self.pair, snapshot_mean=True, sample="private"))
        with self.assertRaises(ValueError):
            self.m.request(dict(action="evidence", path="train.jsonl"))

    def test_reject_unmatched_private_inputs(self):
        for key, value in [("dev_sha256", "bad"), ("dev_count", 5), ("dual", False)]:
            with self.assertRaises(ValueError):
                Comparisons(self.root, {**self.cfg, key: value})
        duplicate = self.rows[:-1] + [self.rows[0]]
        file = self.root / "test.jsonl"
        write_rows(file, duplicate)
        with self.assertRaises(ValueError):
            Comparisons(self.root, dict(self.cfg, dev_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))

    def test_invalid_scores_and_questions_fail_closed(self):
        path = self.m.folder("t0002") / "auxiliary_scores.json"
        original = json.loads(path.read_text())
        rows = original["per_question"]
        for change in [dict(task="other"), dict(primary_metric="acc"), dict(n=3), dict(n_invalid=1),
                       dict(model="other"), dict(question_sha256="other"), dict(primary=.1),
                       dict(per_question=rows + rows[:1]), dict(per_question=rows[:-1] + rows[:1]),
                       dict(per_question=[dict(rows[0], valid=False)] + rows[1:]),
                       dict(per_question=[dict(rows[0], f1=True)] + rows[1:]),
                       dict(per_question=[dict(rows[0], f1=1)] + rows[1:])]:
            with self.subTest(change=change):
                path.write_text(json.dumps({**original, **change}))
                with self.assertRaisesRegex(ValueError, "^comparison unavailable for these tests$"):
                    self.m.request(self.pair)
        path.write_text(json.dumps(original))
        pred = path.with_name("auxiliary_predictions.jsonl")
        vals = [json.loads(x) for x in pred.read_text().splitlines()]
        for bad in [vals[:-1], vals + vals[:1], [dict(vals[0], request_sha256="abc")] + vals[1:]]:
            write_rows(pred, bad)
            with self.assertRaisesRegex(ValueError, "^comparison unavailable for these tests$"):
                self.m.request(self.pair)

    def test_invalid_predictions_keep_original_denominator(self):
        path = self.m.folder("t0002") / "scores.json"
        doc = json.loads(path.read_text())
        doc["n_invalid"] = 1
        zero = next(row for row in doc["per_question"] if not row["f1"])
        zero["valid"] = False
        path.write_text(json.dumps(doc))
        self.m.jobs["t0002"]["n_invalid"] = 1
        got = self.m.request(self.pair)
        self.assertEqual(got["n"], 4)
        self.assertEqual(got["score"]["candidate"], .75)

    def test_bad_queries_cannot_read_private_artifacts(self):
        self.m.jobs["t0003"] = {"state": "failed"}
        for q in [dict(self.pair, candidate=v) for v in ["../x", "t0001", "t0003", "t0004", None, []]] + [
                dict(self.pair, path="anything"), dict(action="shortlist", raw=True)]:
            with self.assertRaises(ValueError):
                self.m.request(q)
        self.m.comparisons = None
        for q in [dict(action="shortlist"), self.pair]:
            with self.assertRaisesRegex(ValueError, "unknown action"):
                self.m.request(q)

    def test_shortlist_snapshot_means_and_reader_leaders(self):
        rows = [(1., 0.), (.75, .75), (.8, .8), (.81, .81), (0., 1.), (.65, .65)]
        jobs = {"t%04d" % i: dict(id="t%04d" % i, label=str(i), state="valid", score=a, weak_score=b,
                                   mean_score=(a+b)/2, sha256=str(i if i != 6 else 2)) for i, (a, b) in enumerate(rows, 1)}
        jobs["t0007"] = {"state": "failed"}
        result = shortlist(jobs)
        self.assertEqual((result["valid_tests"], result["distinct_snapshots"]), (6, 5))
        picks = result["candidates"]
        self.assertEqual([x["label"] for x in picks], ["4", "3", "2", "1", "5"])
        self.assertEqual(picks[2]["mean_range"], [.65, .75])
        self.assertAlmostEqual(picks[2]["mean_score"], .7)
        self.assertEqual(picks[2]["repeats"], 2)
        self.assertEqual(picks[3]["listed_by"], ["score"])
        self.assertEqual(picks[4]["listed_by"], ["weak_score"])

    def test_shortlist_pairs_match_compare_and_hide_input_contents(self):
        self.add("t0003", [1] * 4, [1] * 4, "c")
        self.add("t0004", [0] * 4, [1] * 4, "c")
        q = self.m.folder("t0003") / "auxiliary_predictions.jsonl"
        write_rows(q, [dict(qid=name, request_sha256=h, answer="private-text")
                       for name, h in zip(self.ids, ["c" * 64, "e" * 64, None, "c" * 64])])
        answer = self.m.request(dict(action="shortlist"))
        self.assertEqual(answer["distinct_snapshots"], 3)
        self.assertEqual(len(answer["input_overlap"]), 3)
        self.assertNotIn("t0004", json.dumps(answer))
        for row in answer["input_overlap"]:
            check = self.m.request(dict(action="compare", reference=row["reference"], candidate=row["candidate"]))
            keys = {"reference", "candidate", "n", "comparable_inputs", "changed_inputs", "identical_inputs"}
            self.assertEqual(row, {k: check[k] for k in keys})
            incomplete = "t0003" in (row["reference"], row["candidate"])
            self.assertEqual(row["changed_inputs"], int(incomplete))
            self.assertEqual(row["comparable_inputs"], 4 - int(incomplete))
            self.assertEqual(row["identical_inputs"], not incomplete)
        for marker in ["private-", "c" * 64, "e" * 64, str(self.root)]:
            self.assertNotIn(marker, json.dumps(answer))
        self.assertEqual(self.m.comparisons.load.cache_info().misses, 3)

    def test_shortlist_unavailable_pair_keeps_ranking_without_false_identity(self):
        q = self.m.folder("t0002") / "auxiliary_predictions.jsonl"
        q.write_text("private-invalid")
        answer = self.m.request(dict(action="shortlist"))
        self.assertEqual([x["id"] for x in answer["candidates"]], ["t0002", "t0001"])
        self.assertEqual(answer["input_overlap"], [dict(reference="t0002", candidate="t0001", unavailable=True)])
        for marker in ["private", str(self.root)]:
            self.assertNotIn(marker, json.dumps(answer))

    def test_shortlist_never_compares_incomplete_jobs_or_a_single_snapshot(self):
        self.m.jobs["t0002"]["state"] = "running"
        answer = self.m.request(dict(action="shortlist"))
        self.assertEqual(answer["input_overlap"], [])
        self.assertNotIn("input_note", answer)
        self.assertEqual(self.m.comparisons.load.cache_info().misses, 0)
        self.m.jobs["t0001"]["state"] = "invalid"
        self.assertEqual(self.m.request(dict(action="shortlist"))["candidates"], [])

    def test_verify_matches_real_capture_and_detects_extra_files(self):
        extra = self.ws / "submission/.配置"
        extra.write_text("test")
        value = capture(self.ws, self.root, "example")
        self.assertEqual(workspace_digest(self.ws), value)
        self.entry.chmod(0o755)
        self.assertEqual(workspace_digest(self.ws), value)
        extra.write_text("edit")
        self.assertNotEqual(workspace_digest(self.ws), value)
        extra.unlink()
        self.assertNotEqual(workspace_digest(self.ws), value)
        extra.symlink_to(self.entry)
        with self.assertRaises(ValueError):
            workspace_digest(self.ws)
        extra.unlink()
        self.entry.unlink()
        with self.assertRaises(ValueError):
            workspace_digest(self.ws)

    def test_command_is_opt_in(self):
        (self.public / "train.jsonl").write_bytes(data(TEST_COUNTS["pubmedqa"] + 7))
        for dual, enabled in [("0", "1"), ("1", "0"), ("1", "1")]:
            run = self.base / (dual + enabled)
            (run / "task").mkdir(parents=True)
            record = run / "records"
            record.mkdir()
            with patch.dict(os.environ, RAGENG_TEST_AUX=dual, RAGENG_TEST_PAIRED=enabled):
                if dual == "0":
                    with self.assertRaises(ValueError):
                        prepare("pubmedqa", self.public, run, record)
                    self.assertFalse((record / "test_only").exists())
                    continue
                prepare("pubmedqa", self.public, run, record)
            self.assertEqual((record / "test_only/paired.json").exists(), enabled == "1")
            self.assertFalse((run / "task/paired.json").exists())
            self.assertEqual("export RAGENG_TEST_PAIRED=1" in (run / "task/test").read_text(), enabled == "1")

    def run_submit(self, *args, paired=True, status=0):
        env = dict(WORKSPACE=str(self.ws), RAGENG_TEST_PAIRED="1" if paired else "0")
        with patch.dict(os.environ, env), patch.object(sys, "argv", ["test", "submit", "v0", *args]), \
                patch.object(sys, "stderr", io.StringIO()) as errors, \
                patch.object(sys, "stdout", io.StringIO()) as output, \
                patch.object(client, "query", return_value=dict(id="t0003", state="queued")) as query:
            if status:
                with self.assertRaises(SystemExit) as caught:
                    client.main()
                query.assert_not_called()
                self.assertEqual(output.getvalue(), "")
                return str(caught.exception) + errors.getvalue()
            client.main()
            query.assert_called_once_with(dict(action="submit", label="v0", cpu=2, ram_mib=16384, gpu_mib=8192))
            self.assertEqual(json.loads(output.getvalue()), dict(id="t0003", state="queued"))
            return errors.getvalue()

    def test_incomplete_model_restore_and_retry(self):
        model = self.ws / "index" / "reranker"
        model.mkdir(parents=True)
        names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
        for name in names:
            (model / name).touch()
        result = self.run_submit("--check-model-files", status=1)
        self.assertIn("4 zero-byte", result)
        for name in names:
            self.assertIn("index/reranker/" + name, result)
            self.assertEqual((model / name).read_bytes(), b"")
            (model / name).write_bytes(b"restored")
        self.assertEqual(self.run_submit("--check-model-files"), "")

    def test_model_warning_preserves_unchecked_submissions_and_legacy_modes(self):
        (self.ws / "pytorch_model-00001-of-00002.bin").touch()
        self.assertIn("zero-byte", self.run_submit())
        self.assertEqual(self.run_submit(paired=False), "")
        self.assertIn("unrecognized arguments", self.run_submit("--check-model-files", paired=False, status=2))

    def test_file_check_does_not_read_models_or_follow_links(self):
        (self.ws / "submission" / "__init__.py").touch()
        (self.ws / "ready").touch()
        (self.public / "model.safetensors").touch()
        (self.ws / "ignored").symlink_to(self.public, target_is_directory=True)
        (self.ws / "config.json").symlink_to(self.public / "model.safetensors")
        (self.ws / "adapter_model.safetensors").write_bytes(b"nonempty")
        with patch.object(Path, "open", side_effect=AssertionError("expected metadata only")):
            self.assertEqual(self.run_submit("--check-model-files"), "")
        with self.assertRaises(ValueError):
            workspace_digest(self.ws)

    def test_preflight_error_is_actionable_and_does_not_leak_host_paths(self):
        with patch.object(client, "empty_model_files", side_effect=OSError("/private/exception")):
            result = self.run_submit("--check-model-files", status=1)
            self.assertIn("Could not inspect", result)
            self.assertNotIn("/private", result)
            self.assertIn("Warning", self.run_submit())

    def test_client_over_unix_socket(self):
        self.m.jobs["t0001"]["sha256"] = workspace_digest(self.ws)
        code = """
import json, os, subprocess, sys
os.environ['TEST_SOCKET'] = os.path.join(os.environ['TEST_ONLY_DIR'], 'api.sock')
def call(*args, expected=0):
    p = subprocess.run([sys.executable, '-IB', sys.argv[1], *args], capture_output=True, timeout=10)
    assert p.returncode == expected, p.stderr
    return json.loads(p.stdout)
assert call('shortlist')['distinct_snapshots'] == 2
assert call('compare', 't0001', 't0002')['mean_score']['delta'] == .125
assert call('compare', 't0001', 't0002', '--snapshot-mean')['candidate_repeats'] == 1
assert call('verify', 't0001')['files_match']
assert not call('verify', 't0002', expected=1)['files_match']
"""
        with patch.dict(os.environ, WORKSPACE=str(self.ws), RAGENG_TEST_PAIRED="1"):
            self.assertEqual(supervise(self.m, [sys.executable, "-c", code, HERE / "client.py"]), 0)


if __name__ == "__main__":
    unittest.main()
