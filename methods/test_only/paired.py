"""R04 development-only comparisons. The socket returns aggregates, never examples."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

MODEL = "Llama-3.2-1B-Instruct"
SCORES = ("score", "weak_score", "mean_score")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def summary(left, right, groups):
    """Paired, candidate minus reference. Cluster by paper for document QA."""
    n = len(groups)
    if n < 2 or len(left) != n or len(right) != n:
        raise ValueError("incomplete comparison")
    diff = [b - a for a, b in zip(left, right)]
    delta = statistics.fmean(diff)
    residuals = defaultdict(float)
    for key, value in zip(groups, diff):
        residuals[key] += value - delta
    m = len(residuals)
    if m < 2:
        raise ValueError("insufficient independent groups")
    # Cluster-robust standard error for a mean, reducing to s/sqrt(n) for singletons.
    se = math.sqrt(m / (m - 1) * sum(t * t for t in residuals.values())) / n
    return dict(reference=statistics.fmean(left), candidate=statistics.fmean(right),
                delta=delta, se=se, interval95=[delta - 1.96 * se, delta + 1.96 * se])


def shortlist(jobs):
    """Show distinct tested candidates, with no controller-side selection or restore."""
    grouped = defaultdict(list)
    for row in jobs.values():
        if row["state"] == "valid":
            grouped[row["sha256"]].append(row)
    rows = []
    for repeats in grouped.values():
        # Use one concrete ID as a handle for the snapshot. Comparisons use that exact run.
        first = repeats[0]
        item = dict(id=first["id"], label=first["label"], repeats=len(repeats))
        for key in SCORES:
            item[key] = statistics.fmean(x[key] for x in repeats)
        item["mean_range"] = [min(x["mean_score"] for x in repeats), max(x["mean_score"] for x in repeats)]
        rows.append(item)
    selected = {}
    for key, count in (("mean_score", 3), ("score", 1), ("weak_score", 1)):
        for row in sorted(rows, key=lambda x: -x[key])[:count]:
            selected.setdefault(row["id"], row).setdefault("listed_by", []).append(key)
    return dict(valid_tests=sum(map(len, grouped.values())), distinct_snapshots=len(rows),
                candidates=list(selected.values()))


class Comparisons:
    def __init__(self, root, config):
        if not config["dual"]:
            raise ValueError("paired tests require both readers")
        self.root, self.task = Path(root), config["task"]
        self.digest = config["dev_sha256"]
        raw = (self.root / "test.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.digest:
            raise ValueError("wrong development split")
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.ids = tuple(item["qid"] for item in data)
        if len(self.ids) != config["dev_count"] or len(self.ids) != len(set(self.ids)):
            raise ValueError("invalid development IDs")
        self.groups = self.ids
        if self.task == "qasper":
            self.groups = tuple(item["meta"]["doc_id"] for item in data)
            if any(v is None or v == "" for v in self.groups):
                raise ValueError("missing document group")
        self.load = lru_cache(maxsize=12)(self._load)

    def _read_scores(self, path, metric, expected, invalid, auxiliary=False):
        scores = json.loads(path.read_text())
        if (scores["n"] != len(self.ids) or scores["task"] != self.task
                or scores["primary_metric"] != metric or scores["n_invalid"] != invalid
                or not finite(scores["primary"]) or abs(scores["primary"] - expected) > 1e-9):
            raise ValueError("incompatible score")
        if auxiliary and (scores["model"] != MODEL or scores["question_sha256"] != self.digest):
            raise ValueError("incompatible auxiliary reader")
        items = scores["per_question"]
        if (any(type(row["valid"]) is not bool or (not row["valid"] and row[metric] != 0) for row in items)
                or sum(not row["valid"] for row in items) != invalid):
            raise ValueError("inconsistent invalid count")
        by_id = {row["qid"]: row[metric] for row in items}
        if len(items) != len(self.ids) or by_id.keys() != set(self.ids):
            raise ValueError("incomplete scores")
        values = tuple(by_id[q] for q in self.ids)
        if not all(map(finite, values)) or abs(statistics.fmean(values) - expected) > 1e-9:
            raise ValueError("inconsistent scores")
        return values

    def _load(self, job, metric, q, w, qi, wi):
        path = self.root / "jobs" / job
        strong = self._read_scores(path / "scores.json", metric, q, qi)
        weak = self._read_scores(path / "auxiliary_scores.json", metric, w, wi, auxiliary=True)
        req = {}
        with (path / "auxiliary_predictions.jsonl").open() as stream:
            for line in stream:
                obj = json.loads(line)
                key, digest = obj["qid"], obj.get("request_sha256")
                if key in req or (digest is not None and
                                  (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest))):
                    raise ValueError("inconsistent reader requests")
                req[key] = digest
        if req.keys() != set(self.ids):
            raise ValueError("incomplete reader requests")
        return (strong, weak, tuple((a + b) / 2 for a, b in zip(strong, weak)),
                tuple(req[k] for k in self.ids))

    def _snapshot(self, jobs, row):
        """Average each question over valid repeats, leaving the sample size unchanged."""
        n = len(self.ids)
        sums = [[0.0] * n for _ in SCORES]
        repeats = 0
        requests = None
        for name, item in jobs.items():
            if item["state"] != "valid" or item["sha256"] != row["sha256"]:
                continue
            if (not re.fullmatch(r"t[0-9]{4,}", name) or item["id"] != name
                    or item["primary_metric"] != row["primary_metric"]):
                raise ValueError("invalid repeat")
            values = self.load(name, item["primary_metric"], item["score"], item["weak_score"],
                               item["n_invalid"], item["weak_n_invalid"])
            for acc, scores in zip(sums, values[:3]):
                for i, value in enumerate(scores):
                    acc[i] += value
            # False denotes varying complete requests. Missing data takes precedence.
            if requests is None:
                requests = list(values[3])
            else:
                for i, digest in enumerate(values[3]):
                    if digest is None or requests[i] is None:
                        requests[i] = None
                    elif requests[i] != digest:
                        requests[i] = False
            repeats += 1
        if not repeats:
            raise ValueError("no valid tests for snapshot")
        return tuple(tuple(v / repeats for v in acc) for acc in sums) + (requests, repeats)

    def compute(self, jobs, first, second, snapshot_mean=False):
        if first == second:
            raise ValueError("choose two distinct test IDs")
        rows = []
        for name in (first, second):
            if (not isinstance(name, str) or not re.fullmatch("t[0-9]{4,}", name)
                    or name not in jobs or jobs[name]["state"] != "valid" or jobs[name]["id"] != name):
                raise ValueError("both test IDs must have valid results")
            rows.append(jobs[name])
        if rows[0]["primary_metric"] != rows[1]["primary_metric"]:
            raise ValueError("different metrics")
        same = rows[0]["sha256"] == rows[1]["sha256"]
        if snapshot_mean and same:
            raise ValueError("choose distinct snapshots or omit --snapshot-mean to compare repeats")
        try:
            if snapshot_mean:
                a, b = (self._snapshot(jobs, x) for x in rows)
            else:
                a, b = [self.load(x["id"], x["primary_metric"], x["score"], x["weak_score"],
                                  x["n_invalid"], x["weak_n_invalid"]) for x in rows]
            result = {key: summary(a[i], b[i], self.groups) for i, key in enumerate(SCORES)}
        except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError, RecursionError):
            # Hide host paths, scores for incomplete runs, validation data and raw exceptions.
            raise ValueError("comparison unavailable for these tests") from None
        complete = [(x, y) for x, y in zip(a[3], b[3]) if x is not None and y is not None]
        stable = [(x, y) for x, y in complete if x is not False and y is not False]
        comparable = len(stable)
        changed = sum(x != y for x, y in stable)
        if snapshot_mean:
            result.update(snapshot_mean=True, reference_repeats=a[4], candidate_repeats=b[4],
                          missing_inputs=len(self.ids)-len(complete), varying_inputs=len(complete)-comparable)
        identical = changed == 0 and comparable == len(self.ids)
        lo, hi = result["mean_score"]["interval95"]
        return dict(reference=first, candidate=second, n=len(self.ids), groups=len(set(self.groups)),
                    unit="document" if self.task == "qasper" else "question",
                    comparable_inputs=comparable, changed_inputs=changed, identical_inputs=identical,
                    same_snapshot=same,
                    opposite_directions=result["score"]["delta"] * result["weak_score"]["delta"] < 0,
                    mean_interval_includes_zero=lo <= 0 <= hi, **result)

    def input_overlap(self, jobs, candidates):
        """Compare first valid runs. A shortlist holds at most five snapshot handles."""
        out = []
        for left, right in combinations(candidates, 2):
            first, second = left["id"], right["id"]
            try:
                pair = self.compute(jobs, first, second)
            except ValueError:
                # Preserve the ranking when an archived request is unavailable.
                # Never classify incomplete data as unchanged or reveal a host error.
                out.append(dict(reference=first, candidate=second, unavailable=True))
                continue
            out.append({key: pair[key] for key in ("reference", "candidate", "n",
                                                    "comparable_inputs", "changed_inputs", "identical_inputs")})
        return out

    def request(self, jobs, data):
        action = data["action"]
        fields = {"action", "reference", "candidate"}
        if action == "compare" and set(data) in (fields, fields | {"snapshot_mean"}):
            mode = data.get("snapshot_mean", False)
            if type(mode) is not bool:
                raise ValueError("invalid comparison request")
            answer = self.compute(jobs, data["reference"], data["candidate"], mode)
        elif action == "shortlist" and set(data) == {"action"}:
            answer = shortlist(jobs)
            answer["input_overlap"] = self.input_overlap(jobs, answer["candidates"])
            if answer["input_overlap"]:
                answer["input_note"] = (
                    "Counts use the first valid test of each snapshot. If few reader inputs changed, "
                    "also check an independently designed alternative on separate visible examples. "
                    "Formatting alone can change inputs."
                )
        else:
            raise ValueError("invalid comparison request")
        with (self.root / "comparisons.jsonl").open("a") as log:
            event = dict(time=time.time(), action=action)
            if action == "compare":
                event.update(reference=answer["reference"], candidate=answer["candidate"],
                             changed=answer["changed_inputs"], same=answer["identical_inputs"])
                if answer.get("snapshot_mean"):
                    event.update({k: answer[k] for k in ("snapshot_mean", "reference_repeats",
                                                         "candidate_repeats", "missing_inputs", "varying_inputs")})
            log.write(json.dumps(event, allow_nan=False) + "\n")
        return answer
