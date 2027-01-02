"""Exercise only synthetic, agent-visible training examples. No controllers or models."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import client
from prepare import prepare, TEST_COUNTS


def lines(items):
    return "".join(json.dumps(item) + "\n" for item in items)


def passage(name="p", value="no mention"):
    return dict(doc_id=name, text=value)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.task = Path(tmp.name) / "task"
        self.task.mkdir()
        self.train = [dict(qid="question-" + str(i), supporting_doc_ids=["p", "z"],
                           answers=["Needle Spelling", "short"]) for i in range(5)]
        (self.task / "task.json").write_text(json.dumps(dict(name="musique")))
        (self.task / "train.jsonl").write_text(lines(self.train))
        self.rows = [dict(qid=q["qid"], passages=[]) for q in self.train]
        self.rows[0]["passages"] = [passage(), dict(passage("z"), title="Ｎeedle-Spelling")]
        self.rows[1]["passages"] = [passage(value="shorter"), passage(), passage(value="a short word"),
                                    passage(), passage("z")]
        self.rows[2]["passages"] = [passage("p", "short"), passage("z")]
        self.rows[2]["over_budget"] = True
        self.rows[3] = dict(qid="question-3", error="private error")

    def call(self, data, expected=None):
        return client.visible_evidence(self.task, io.StringIO(lines(data)), expected)

    def test_raw_support_order_aliases_and_failures(self):
        r = self.call(self.rows, 5)
        self.assertEqual((r["n"], r["empty"], r["failed_or_over_budget"]), (5, 1, 2))
        self.assertEqual(r["mean_passages"], 7 / 5)
        self.assertEqual(r["all_support_docs"], dict(n=5, first_four=.2, all=.4))
        self.assertEqual(r["answer_mention"], dict(n=5, first_two=.2, all=.4))
        self.assertEqual(r, self.call(self.rows[::-1]))
        self.assertNotEqual(r["sample_sha256"], self.call(self.rows[:-1])["sample_sha256"])
        for marker in ("question-0", "Needle", "private", "shorter", str(self.task)):
            self.assertNotIn(marker, json.dumps(r))

    def test_no_token_or_cross_boundary_match_and_missing_support_labels(self):
        self.train[0].pop("supporting_doc_ids")
        self.train[1]["supporting_doc_ids"] = []
        self.train[1]["answers"] = ["..."]
        (self.task / "train.jsonl").write_text(lines(self.train))
        self.rows[0]["passages"] = [dict(passage(value="Spelling shortened"), title="needle")]
        report = self.call(self.rows[:2])
        self.assertNotIn("all_support_docs", report)
        self.assertEqual(report["answer_mention"], dict(n=1, first_two=0., all=0.))

    def test_retrieval_only_reports_char_budget_and_omits_class_labels(self):
        (self.task / "task.json").write_text(json.dumps(dict(name="pubmedqa")))
        self.rows[0]["passages"] = [passage(value="a" * 32000)]
        r = self.call(self.rows)
        self.assertNotIn("answer_mention", r)
        self.assertEqual(r["above_packing_char_budget"], 1)
        self.assertEqual(r["stage"], "raw_retrieval")

    def test_invalid_samples_never_emit_partial_results_or_contact_host(self):
        invalid = [[], self.rows[:2], [self.rows[0]] * 5,
                   [dict(qid="unseen", passages=[])], [dict(qid="question-0", passages=[{}])],
                   [dict(qid="question-0", passages=[passage(value="")])]]
        for rows in invalid:
            with self.subTest(rows=len(rows)), patch.dict(os.environ, TASK_DIR=str(self.task),
                                                         RAGENG_TEST_PAIRED="1"), \
                    patch.object(sys, "argv", ["test", "evidence", "--expected", "5"]), \
                    patch.object(sys, "stdin", io.StringIO(lines(rows))), \
                    patch.object(sys, "stdout", io.StringIO()) as out, \
                    patch.object(client, "query") as query, \
                    self.assertRaisesRegex(SystemExit, "^Check evidence.jsonl"):
                client.main()
            self.assertFalse(out.getvalue())
            query.assert_not_called()

    def test_launcher_accepts_only_visible_train_and_paired_mode(self):
        src = self.task.parent / "source"
        src.mkdir()
        count = TEST_COUNTS["webqsp"] + 10
        raw = [dict(qid=f"q{i}", question=f"Example {i}", answers=["blue"]) for i in range(count)]
        (src / "train.jsonl").write_text(lines(raw))
        for switch in ("0", "1"):
            run = self.task.parent / ("run" + switch)
            work = run / "task"
            private = run / "records"
            work.mkdir(parents=True)
            private.mkdir()
            with patch.dict(os.environ, RAGENG_TEST_AUX="1", RAGENG_TEST_PAIRED=switch):
                prepare("webqsp", src, run, private)
            (work / "task.json").write_text('{"name":"webqsp"}')
            visible = json.loads((work / "train.jsonl").read_text().splitlines()[0])
            other = json.loads((private / "test_only/test.jsonl").read_text().splitlines()[0])

            def cli(q):
                stream = lines([dict(qid=q["qid"], passages=[passage(value="blue")])])
                return subprocess.run([work / "test", "evidence", "--expected", "1"], env={"TASK_DIR": str(work)},
                                      input=stream, text=True, capture_output=True, timeout=8)

            proc = cli(visible)
            if switch == "0":
                self.assertEqual(proc.returncode, 2)
                continue
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["answer_mention"]["all"], 1.0)
            self.assertEqual(cli(other).returncode, 1)
            self.assertNotIn(other["qid"], cli(other).stderr)


if __name__ == "__main__":
    unittest.main()
