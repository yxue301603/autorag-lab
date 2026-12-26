import json
import unittest

from test_contract import best_test_job, public_result


def job(identity, score, latency, **overrides):
    result = dict(score=score, latency_mean=latency, n=720,
                  questions_sha256="fixed", gateway_audit="passed", completed_at=10)
    result.update(overrides)
    return dict(id=identity, kind="validate", state="valid", result=json.dumps(result))


class ContractTest(unittest.TestCase):
    def test_accuracy_then_latency(self):
        rows = [job("fast", .7, .01), job("slow", .8, 1), job("best", .8, .5)]
        self.assertEqual(best_test_job(rows, 720, "fixed")["id"], "best")

    def test_complete_same_set_healthy_required(self):
        rows = [job("partial", 1, 0, n=719),
                job("other", 1, 0, questions_sha256="other"),
                job("broken", 1, 0, gateway_audit="failed"),
                job("nan", float("nan"), 0), job("good", .5, 1)]
        self.assertEqual(best_test_job(rows, 720, "fixed")["id"], "good")

    def test_no_fallback_to_untested_workspace(self):
        with self.assertRaises(RuntimeError):
            best_test_job([], 720, "fixed")

    def test_feedback_whitelist(self):
        result = public_result(dict(state="failed", reason="SECRET QUESTION",
                                    predictions=["SECRET ANSWER"], score=None,
                                    path="/sealed/test.jsonl"))
        self.assertEqual(result, dict(state="failed", score=None))

    def test_equal_scores_use_completion_order(self):
        rows = [job("later", .8, .5, completed_at=12), job("earlier", .8, .5)]
        self.assertEqual(best_test_job(rows, 720, "fixed")["id"], "earlier")


if __name__ == "__main__":
    unittest.main()
