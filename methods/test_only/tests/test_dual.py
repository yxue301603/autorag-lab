"""Offline contract tests for the optional second development reader."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from auxiliary import MODEL, requests_for
from manager import Manager, feedback
from prepare import TEST_COUNTS, prepare


class Dual(unittest.TestCase):
    def setUp(self):
        ctx = tempfile.TemporaryDirectory()
        self.addCleanup(ctx.cleanup)
        self.base = Path(ctx.name)
        self.log = self.base / "gateway.jsonl"
        self.good = {"event": "call", "status": 200, "qid": "id:reader",
                     "request": {"model": "generator", "temperature": 0, "max_tokens": 512,
                                 "messages": [{"role": "user", "content": "test"}],
                                 "chat_template_kwargs": {"enable_thinking": False}}}
        self.ev = {"id": {}, "err": {"error": "retrieval_error"}, "late": {"over_budget": True}}

    def replay(self, lines):
        self.log.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return requests_for(self.log, self.ev, set(self.ev))

    def test_fixed_messages_only(self):
        self.good["request"]["messages"][0]["content"] = "one\u2028two\u2029three"
        calls = self.replay([{"event": "call", "qid": "id", "request": {"secret": True}},
                             {"event": "open", "qid": "id:reader"}, self.good])
        self.assertEqual(calls, {"id": self.good["request"]})

    def test_no_unknown_ids_duplicates_or_partial_coverage(self):
        for lines in [[], [self.good, self.good], [{**self.good, "qid": "err:reader"}],
                      [{**self.good, "qid": "extra:reader"}], [{**self.good, "status": 503}]]:
            with self.assertRaises(ValueError):
                self.replay(lines)

    def test_generation_settings_and_body_are_fixed(self):
        for extra in [dict(stream=True), dict(max_tokens=256), dict(temperature=1), dict(messages=[]),
                      dict(chat_template_kwargs={"enable_thinking": True}), dict(model="different")]:
            with self.assertRaises(ValueError):
                self.replay([{**self.good, "request": {**self.good["request"], **extra}}])

    def test_dual_feedback_requires_both_and_recomputes_mean(self):
        cfg = dict(dev_count=3, dev_sha256="ok", dual=True)
        res = dict(state="valid", score=.75, weak_score=.25, mean_score=1, primary_metric="acc",
                   n=3, n_invalid=1, weak_n_invalid=0, latency_mean=.125, gateway_audit="passed",
                   dev_sha256="ok", per_question="secret")
        out = feedback(res, cfg)
        self.assertEqual(out["mean_score"], .5)
        self.assertEqual(out["score"], .75)
        self.assertNotIn("secret", json.dumps(out))
        for change in [dict(weak_score=float("nan")), dict(weak_score=False), dict(weak_score=None),
                       dict(weak_score=2), dict(weak_n_invalid=-1), dict(weak_n_invalid=3)]:
            self.assertEqual(feedback({**res, **change}, cfg), {"state": "incomplete"})
        self.assertNotIn("weak_score", feedback(res, {**cfg, "dual": False}))

    def test_repeated_dual_snapshot_ignores_failures_and_other_files(self):
        m = Manager.__new__(Manager)
        m.config = {"dual": True}
        m.jobs = {"a": dict(state="valid", sha256="same", score=.5, weak_score=.1, mean_score=.3),
                  "b": dict(state="valid", sha256="same", score=.3, weak_score=.7, mean_score=.5),
                  "c": dict(state="failed", sha256="same"),
                  "d": dict(state="valid", sha256="other", score=1, weak_score=1, mean_score=1)}
        value = m.status("a")["same_snapshot"]
        self.assertEqual(value["tests"], 2)
        self.assertEqual(value["weak_score"], dict(low=.1, high=.7))
        self.assertEqual(value["mean_score"], dict(low=.3, high=.5))

    def test_cwq_prepare_private_manifest_and_switch(self):
        self.assertEqual(TEST_COUNTS["cwq"], 2000)
        public = self.base / "public"
        public.mkdir()
        (public / "train.jsonl").write_text("".join(
            json.dumps({"qid": str(i), "question": str(i), "answers": ["a"]}) + "\n"
            for i in range(2100)))
        for flag in ["0", "1"]:
            run = self.base / flag
            (run / "task").mkdir(parents=True)
            rec = run / "records"
            rec.mkdir()
            with patch.dict(os.environ, RAGENG_TEST_AUX=flag):
                prepare("cwq", public, run, rec)
            marker = rec / "test_only/dual.json"
            self.assertEqual(marker.exists(), flag == "1")
            if flag == "1":
                self.assertEqual(json.loads(marker.read_text())["auxiliary"], MODEL)
            self.assertFalse((run / "task/test.jsonl").exists())
            self.assertFalse((run / "task/dual.json").exists())
            self.assertEqual(len((run / "task/train.jsonl").read_text().splitlines()), 100)
