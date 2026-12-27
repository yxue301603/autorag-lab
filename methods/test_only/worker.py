"""Run one development test using the native evaluator, Qwen reader and task score."""
import json
import os
from pathlib import Path
import signal
import sys
import traceback
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "abc_parallel/live"))
from official_validation import Attempt, InfrastructureFailure, ResourceExceeded
from sealed_checks import json_lines
from version_queue import atomic_json


def audit_reader(output):
    """Only the host gateway log counts. Retrieval calls cannot mask a dead reader."""
    seen, successful = set(), set()
    tokens = 0
    errors = 0
    for row in json_lines(output / "gateway.jsonl"):
        event = row.get("event")
        if event == "upstream_error" or row.get("status") in (401, 403):
            errors += 1
        if event != "call" or not str(row.get("qid", "")).endswith(":reader"):
            continue
        key = row["qid"][:-7]
        if key in seen or row["status"] != 200:
            errors += 1
        else:
            successful.add(key)
            tokens += (row.get("usage") or {}).get("completion_tokens") or 0
        seen.add(key)
    for prediction in json_lines(output / "predictions.jsonl"):
        if str(prediction.get("error")).startswith("reader:"):
            errors += 1
        if not prediction.get("error") and prediction["qid"] not in successful:
            errors += 1
    report = dict(passed=errors == 0, successful_calls=len(successful), platform_errors=errors,
                  generation_anomaly=not successful or not tokens, completion_tokens=tokens)
    atomic_json(output / "gateway_platform_audit.json", report)
    if not report["passed"] or report["generation_anomaly"]:
        raise InfrastructureFailure("Incomplete or unhealthy fixed reader")
    return report


class TestAttempt(Attempt):
    def check_limits(self):
        # We are a Linux subreaper. Reap adopted relay children promptly so
        # evaluator.py can observe that the service process group is gone.
        for proc in self.process.children():
            if proc.pid not in getattr(self, "launched", set()):
                try:
                    os.waitpid(proc.pid, os.WNOHANG)
                except ChildProcessError:
                    pass
        super().check_limits()

    def audit_gateway(self):
        return audit_reader(self.output)

    def run(self, command, name):
        self.stage = name
        if name == "evaluator":
            command = [*command, "--fresh-admin"]
        super().run(command, name)
        if name != "evaluator":
            return
        # evaluator.py has stopped the sandbox. Release the GPU and all but one
        # CPU only if no service descendants remain. RAM stays reserved.
        children = self.process.children(recursive=True)
        if any(child.pid != self.gateway_pid for child in children):
            return
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        for child in children:
            child.cpu_affinity([cpu])
        self.row["gpu_mb"] = 0
        self.environment.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        self.check_limits()
        atomic_json(self.output / "released.json", {"cpu": cpu})

    def start(self, command, name, environment=None):
        process = super().start(command, name, environment)
        self.launched = getattr(self, "launched", set()) | {process.pid}
        if name == "gateway":
            self.gateway_pid = process.pid
        return process


def stop(signum, frame):
    raise TimeoutError("Development test closed")


def run(root, job):
    output = root / "jobs" / job
    config = json.loads((root / "config.json").read_text())
    resources = json.loads((output / "resources.json").read_text())
    row = dict(id=job, snapshot="snapshots/" + job, gpu_mb=resources["gpu_mib"], ram_mb=resources["ram_mib"])
    queue = SimpleNamespace(root=root, config=config, status=lambda _: row)
    runner = None
    signal.signal(signal.SIGTERM, stop)
    try:
        runner = TestAttempt(queue, job, output)
        runner.stage = "startup"
        if not row["gpu_mb"]:
            runner.environment["CUDA_VISIBLE_DEVICES"] = ""
        result = runner.evaluate()
        if config.get("dual"):
            runner.run([config["vllm_python"], "-B", str(Path(__file__).with_name("auxiliary.py")),
                        "score", str(root), job], "auxiliary")
            aux = json.loads((output / "auxiliary_scores.json").read_text())
            if (aux["n"] != result["n"] or aux["primary_metric"] != result["primary_metric"]
                    or aux["question_sha256"] != result["dev_sha256"]
                    or aux["model"] != "Llama-3.2-1B-Instruct"):
                raise InfrastructureFailure("Auxiliary result not comparable")
            result.update(weak_score=aux["primary"], weak_n_invalid=aux["n_invalid"],
                          mean_score=(result["score"] + aux["primary"]) / 2)
    except Exception as exc:
        traceback.print_exc()
        state = "failed"
        if isinstance(exc, ResourceExceeded):
            state = "gpu_exceeded" if "GPU" in str(exc) else "ram_exceeded"
        elif isinstance(exc, TimeoutError):
            state = "incomplete"
        elif isinstance(exc, InfrastructureFailure):
            state = "infrastructure_failure"
        result = dict(state=state, stage=getattr(runner, "stage", "startup"))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if runner:
            runner.cleanup()
    atomic_json(output / "result.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
