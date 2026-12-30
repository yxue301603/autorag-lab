"""Single writer for the per-run test queue. No candidate selection or workspace writes."""
from dataclasses import asdict
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from resources import FIELDS, Resources, capacity

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "abc_parallel/live"))
from version_queue import atomic_json

BUSY = {"copying", "queued", "running"}
FAILURES = {"gpu_exceeded", "ram_exceeded", "incomplete", "infrastructure_failure", "failed"}
STAGES = {"startup", "evaluator", "corpus_check", "reader", "score", "auxiliary"}


def remove_copy(path):
    # A snapshot can include read-only directories (model bundles, indices).
    # chmod only our private copy, never a link in a candidate's scratch tree.
    try:
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            for directory, _, _ in os.walk(path, followlinks=False):
                os.chmod(directory, 0o700)
            shutil.rmtree(path)
    except OSError:
        logging.exception("Could not remove private test files at %s", path)


def feedback(result, config):
    """Strict projection. Do not return traces, exception strings or host paths."""
    state = result.get("state")
    if state in FAILURES:
        stage = result.get("stage")
        return {"state": state, "stage": stage if stage in STAGES else "unknown"}
    n = config["dev_count"]
    invalid = result.get("n_invalid")
    score, latency = result.get("score"), result.get("latency_mean")
    metric = result.get("primary_metric")
    if (state != "valid" or result.get("gateway_audit") != "passed"
            or result.get("dev_sha256") != config["dev_sha256"] or result.get("n") != n
            or result.get("delivery_failed") or type(invalid) is not int or not 0 <= invalid < n
            or not isinstance(metric, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", metric)
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in (score, latency))
            or latency < 0 or not 0 <= score <= 1):
        return {"state": "incomplete"}
    reply = dict(state="valid", score=score, primary_metric=metric, latency_mean=latency,
                 n=n, n_invalid=invalid)
    if config.get("dual"):
        weak = result.get("weak_score")
        errors = result.get("weak_n_invalid")
        if (type(weak) not in (float, int) or not math.isfinite(weak) or not 0 <= weak <= 1
                or type(errors) is not int or not 0 <= errors < n):
            return {"state": "incomplete"}
        reply.update(weak_score=weak, weak_n_invalid=errors, mean_score=(score + weak) / 2)
    return reply


class Manager:
    def __init__(self, root, config, meter, worker=HERE / "worker.py"):
        self.root, self.config, self.meter, self.worker = root, config, meter, worker
        self.workspace = Path(config["run_path"]) / "workspace"
        self.deadline = config["drain_deadline"]
        self.jobs = {}
        self.processes = {}
        self.allocations = {}
        self.free, self.usage = meter.sample([])
        self.next_sample = 0
        self.comparisons = None
        if config.get("paired"):
            from paired import Comparisons
            self.comparisons = Comparisons(root, config)
        (root / "jobs").mkdir()
        (root / "snapshots").mkdir()
        atomic_json(root / "config.json", config)

    def folder(self, job):
        return self.root / "jobs" / job

    def update(self, job, **fields):
        row = self.jobs[job]
        row.update(fields)
        atomic_json(self.folder(job) / "status.json", row)
        with (self.root / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"time": time.time(), **row}, allow_nan=False) + "\n")

    def plan(self, need):
        active = [(allocation, self.usage.get(self.processes[job].pid, Resources(0, 0, 0)))
                  for job, (allocation, _) in self.allocations.items()]
        return capacity(self.meter.budget, need, active, self.free, self.meter.headroom)

    def status(self, job):
        row = dict(self.jobs[job])
        if row["state"] == "queued":
            row["waiting_for"] = self.plan(Resources(**row["request"]))["waiting_for"]
        if row["state"] == "valid":
            scores = [other["score"] for other in self.jobs.values()
                      if other["state"] == "valid" and other["sha256"] == row["sha256"]]
            if len(scores) > 1:
                row["same_snapshot"] = dict(tests=len(scores), low=min(scores), high=max(scores))
                if self.config.get("dual"):
                    for key in ("weak_score", "mean_score"):
                        values = [x[key] for x in self.jobs.values()
                                  if x["state"] == "valid" and x["sha256"] == row["sha256"]]
                        row["same_snapshot"][key] = dict(low=min(values), high=max(values))
        return row

    def request(self, data):
        if not isinstance(data, dict):
            raise ValueError("invalid request")
        action = data.get("action")
        remaining = max(0, int(self.deadline - time.time()))
        if self.comparisons is not None and action in ("compare", "shortlist"):
            return self.comparisons.request(self.jobs, data)
        if action == "status" and data.keys() <= {"action", "id"}:
            job = data.get("id")
            if job is None:
                return dict(seconds_left=remaining, tests=[self.status(j) for j in self.jobs])
            if not isinstance(job, str) or job not in self.jobs:
                raise ValueError("unknown test id")
            return self.status(job)
        if action not in ("capacity", "submit"):
            raise ValueError("unknown action")
        if set(data) != {"action", *FIELDS} | ({"label"} if action == "submit" else set()):
            raise ValueError("unexpected request fields")
        need = Resources.requested(data)
        plan = self.plan(need)
        if action == "capacity":
            return dict(seconds_left=remaining, **plan)
        label = data["label"]
        if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", label):
            raise ValueError("use 1-60 letters, digits, dots, hyphens or underscores")
        if remaining <= 0:
            raise ValueError("build deadline reached")
        if not plan["ceiling"]["slots"]:
            raise ValueError("request exceeds budget for " + ", ".join(plan["ceiling"]["limited_by"]))
        if any(row["state"] == "copying" for row in self.jobs.values()):
            raise ValueError("workspace copy in progress, retry after submit acknowledges")
        job = f"t{len(self.jobs) + 1:04d}"
        self.folder(job).mkdir()
        self.jobs[job] = dict(id=job, label=label, request=asdict(need))
        self.update(job, state="copying", submitted_at=time.time())
        self.launch(job, HERE / "snapshot.py", self.workspace, self.root, job)
        return self.status(job)

    def launch(self, job, script, *args):
        with (self.folder(job) / "host.log").open("a") as log:
            self.processes[job] = subprocess.Popen(
                [sys.executable, "-B", script, *args], start_new_session=True,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def finish(self, job, **fields):
        self.allocations.pop(job, None)
        self.update(job, completed_at=time.time(), **fields)
        # No automatic restore. Keep hashes, resource records and private audit outputs.
        for path in (self.root / "snapshots" / job, self.folder(job) / "scratch"):
            remove_copy(path)

    def poll(self):
        for job, proc in list(self.processes.items()):
            row = self.jobs[job]
            folder = self.folder(job)
            code = proc.poll()
            if code is None:
                if job in self.allocations and row["stage"] == "retrieval" and (folder / "released.json").exists():
                    need, cpus = self.allocations[job]
                    self.allocations[job] = Resources(1, need.ram_mib, 0), cpus[:1]
                    self.update(job, stage="reader", released_at=time.time())
                continue
            del self.processes[job]
            if row["state"] == "copying":
                if code or not (folder / "captured.json").exists():
                    self.finish(job, state="copy_failed")
                else:
                    digest = json.loads((folder / "captured.json").read_text())["sha256"]
                    self.update(job, state="queued", sha256=digest, queued_at=time.time())
            elif code or not (folder / "result.json").exists():
                self.finish(job, state="worker_failed")
            else:
                result = json.loads((folder / "result.json").read_text())
                self.finish(job, **feedback(result, self.config))

    def tick(self):
        self.poll()
        if time.monotonic() < self.next_sample or time.time() >= self.deadline:
            return
        pids = [self.processes[j].pid for j in self.allocations]
        try:
            self.free, self.usage = self.meter.sample(pids)
        except (OSError, subprocess.SubprocessError, ValueError):
            # No positive reservations against an unknown device state.
            self.free, self.usage = Resources(0, 0, 0), {}
        self.next_sample = time.monotonic() + 1
        for job, row in self.jobs.items():
            if row["state"] != "queued" or time.time() >= self.deadline:
                continue
            need = Resources(**row["request"])
            if not self.plan(need)["now"]["slots"]:
                continue
            taken = {cpu for _, cpus in self.allocations.values() for cpu in cpus}
            cpus = sorted(set(self.meter.cpus) - taken)[:need.cpu]
            assert len(cpus) == need.cpu
            atomic_json(self.folder(job) / "resources.json", dict(cpu_ids=cpus, **asdict(need)))
            self.launch(job, self.worker, self.root, job)
            self.allocations[job] = need, cpus
            self.update(job, state="running", stage="retrieval", started_at=time.time())

    def close(self):
        for job, proc in self.processes.items():
            if proc.poll() is None:
                try:
                    if self.jobs[job]["state"] == "copying":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()  # worker.py cleans its own evaluator descendants
                except ProcessLookupError:
                    pass
        limit = time.monotonic() + 12
        for proc in self.processes.values():
            try:
                proc.wait(timeout=max(0, limit - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        self.processes.clear()
        for job, row in self.jobs.items():
            if row["state"] in BUSY:
                self.finish(job, state="closed")
