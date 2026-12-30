"""Opt-in build wrapper. The original agent remains the only owner of WORKSPACE."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socketserver
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

from manager import Manager
from resources import Meter


def owns_gateway(argv, record):
    """Login-node aliases and compute-node mounts may spell the same path differently."""
    try:
        log = argv[argv.index("--log") + 1]
    except (IndexError, ValueError):
        return False
    return Path(log).resolve() == (record / "gateway_build.jsonl").resolve()


class Handler(socketserver.StreamRequestHandler):
    timeout = 1

    def handle(self):
        try:
            raw = self.rfile.readline(4097)
            if len(raw) > 4096 or not raw.endswith(b"\n"):
                return
            try:
                request = json.loads(raw)
            except (ValueError, RecursionError):
                request = None
            try:
                reply = self.server.manager.request(request)
            except ValueError as exc:
                reply = {"error": str(exc)}
            self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")
        except (TimeoutError, ConnectionError):
            return


def configuration(root, run_id):
    import psutil
    from port_guard import listener_pids

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Invalid run ID")
    if os.environ["SANDBOX"] not in {"singularity", "bwrap"}:
        raise RuntimeError("Tests require isolated services")
    run = root / "runs" / run_id
    rec = root / "records" / run_id
    private = rec / "test_only"
    split = json.loads((private / "split.json").read_text())
    metadata = json.loads((rec / "run.json").read_text())
    if metadata["task"] != split["task"] or metadata["evaluation_protocol"] != "fixed-evidence-v1":
        raise RuntimeError("Split does not match this task")
    for path, key in ((private / "test.jsonl", "test_sha256"), (run / "task/train.jsonl", "visible_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != split[key]:
            raise RuntimeError("Development split changed")
    url = os.environ["LLM_BASE_URL"].removesuffix("/v1")
    endpoint = urlsplit(url)
    if endpoint.hostname != "127.0.0.1" or not endpoint.port:
        raise RuntimeError("Expected the local build gateway")
    owners = listener_pids(endpoint.port)
    if len(owners) != 1 or None in owners or not owns_gateway(psutil.Process(owners.pop()).cmdline(), rec):
        raise RuntimeError("Wrong build gateway")
    gpu = subprocess.check_output([sys.executable, "-c", "import torch; assert torch.cuda.device_count()==1; "
                                   "print(torch.cuda.get_device_properties(0).uuid)"], text=True).strip()
    if not gpu.startswith("GPU-"):
        gpu = "GPU-" + gpu
    dual = (private / "dual.json").is_file()
    if dual:
        from auxiliary import MODEL
        ready = json.loads((private / "auxiliary_ready.json").read_text())
        if (ready["model"] != MODEL or not os.environ.get("RAGENG_AUX_SOCKET")
                or not Path(os.environ["RAGENG_AUX_SOCKET"]).is_socket()):
            raise RuntimeError("Auxiliary development reader unavailable")
    paired = (private / "paired.json").is_file()
    if paired and (not dual or json.loads((private / "paired.json").read_text()) != {"version": 1}):
        raise RuntimeError("Invalid paired comparison configuration")
    deadline = int((run / "task/.deadline").read_text())
    return private, dict(task=split["task"], dual=dual, paired=paired, run_path=str(run), upstream_root=str(root),
                         dev_path=str(private / "test.jsonl"), dev_sha256=split["test_sha256"],
                         dev_count=split["test_count"], response_mode="evidence", gpu_uuid=gpu,
                         corpus_dir=str(run / "task/corpus"), build_gateway=url, drain_deadline=deadline,
                         vllm_python=os.environ["VLLM_PY"], base_python=os.environ["RAG_BASE_PY"],
                         budget_calls=int(os.environ["BUDGET_CALLS"]), budget_tokens=int(os.environ["BUDGET_TOKENS"]),
                         budget_seconds=int(os.environ["BUDGET_SECONDS"]))


def supervise(manager, command):
    agent = None
    with tempfile.TemporaryDirectory(prefix="rag-test-", dir="/tmp") as directory:
        with socketserver.UnixStreamServer(str(Path(directory) / "api.sock"), Handler) as server:
            server.timeout = 0.2
            server.manager = manager
            try:
                agent = subprocess.Popen(command, env=dict(os.environ, TEST_ONLY_DIR=directory))
                while agent.poll() is None and time.time() < manager.deadline:
                    manager.tick()
                    server.handle_request()
            finally:
                manager.close()
                if agent is not None and sys.exc_info()[0] is not None:
                    agent.terminate()
                    agent.wait(timeout=10)
    # Let the original harness finish its session and trace cleanup under its own clock.
    return agent.wait()


def main(run_id, system):
    root = Path(os.environ["RAGENG_ROOT"]).resolve()
    private, config = configuration(root, run_id)
    meter = Meter(config["gpu_uuid"])
    manager = Manager(private, config, meter)
    command = ["bash", str(root / "agents/run_agent.sh"), run_id, system]
    code = supervise(manager, command)
    (private / "agent_exit_code").write_text(str(code) + "\n")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main(*sys.argv[1:])
