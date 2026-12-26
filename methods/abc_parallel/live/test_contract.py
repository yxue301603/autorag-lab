"""Aggregate-only feedback and deterministic selection for sealed test runs."""
import json
import math


def public_result(result):
    if not result:
        return None
    allowed = ("state", "score", "n", "n_invalid", "primary_metric", "latency_mean")
    return {key: result[key] for key in allowed if key in result}


def best_test_job(jobs, test_count, test_sha256):
    candidates = []
    for job in jobs:
        if job["kind"] != "validate" or job["state"] != "valid":
            continue
        result = json.loads(job["result"])
        score, latency = result.get("score"), result.get("latency_mean")
        if result.get("n") != test_count or result.get("questions_sha256") != test_sha256:
            continue
        if result.get('delivery_failed') or result.get('n_invalid', 0) >= test_count:
            continue
        if result.get("gateway_audit") != "passed":
            continue
        if not isinstance(score, (float, int)) or not isinstance(latency, (float, int)):
            continue
        if not math.isfinite(score) or not math.isfinite(latency) or latency < 0:
            continue
        candidates.append(((-score, latency, result["completed_at"], job["id"]), job))
    if not candidates:
        raise RuntimeError("No complete, healthy sealed-test result is available")
    return min(candidates, key=lambda pair: pair[0])[1]
