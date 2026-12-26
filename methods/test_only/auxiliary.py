"""Host-only secondary development reader. No access to official test splits."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

MODEL = "Llama-3.2-1B-Instruct"
HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def client():
    import httpx
    uds = Path(os.environ["RAGENG_AUX_SOCKET"])
    if (not uds.is_absolute() or uds.parent.stat().st_uid != os.getuid()
            or uds.parent.stat().st_mode & 0o077):
        raise RuntimeError("Auxiliary reader needs a private socket directory")
    return httpx.Client(transport=httpx.HTTPTransport(uds=str(uds)), base_url="http://localhost",
                        trust_env=False, timeout=90,
                        headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})


def check(model, root):
    import httpx
    if model.name != MODEL:
        raise ValueError("Unexpected auxiliary model")
    started = time.monotonic()
    with client() as http:
        while True:
            try:
                res = http.get("/v1/models", timeout=5)
                if res.status_code in {401, 403}:
                    raise RuntimeError("Reader authorization failed")
                if res.status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() - started > 720:
                raise RuntimeError("Auxiliary model startup timeout")
            time.sleep(2)
        info = res.json()["data"]
        if not any(x["id"] == "generator" and Path(x["root"]).resolve() == model.resolve()
                   for x in info):
            raise RuntimeError("Wrong auxiliary model identity")
        test = http.post("/v1/chat/completions", json={
            "model": "generator", "messages": [{"role": "user", "content": "Reply with only READY."}],
            "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        test.raise_for_status()
        choice = test.json()["choices"][0]
        if not (choice["message"]["content"] or "").strip() or choice["finish_reason"] == "length":
            raise RuntimeError("Auxiliary reader smoke failed")
    dump(root / "auxiliary_ready.json", {
        "model": MODEL, "config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
        "startup_seconds": time.monotonic() - started, "ready_at": time.time()})


def requests_for(log, evidence, expected):
    # Use only the evaluator's post-retrieval calls. Never forward candidate requests.
    eligible = {q for q, row in evidence.items() if not row.get("error") and not row.get("over_budget")}
    if set(evidence) != expected or not eligible:
        raise ValueError("Question/evidence mismatch")
    calls = {}
    for event in rows(log):
        key = event.get("qid")
        if event.get("event") != "call" or not isinstance(key, str) or not key.endswith(":reader"):
            continue
        qid = key[:-7]
        req = event["request"]
        if (qid not in eligible or qid in calls or event.get("status") != 200
                or req.get("model") != "generator" or req.get("temperature") != 0
                or req.get("max_tokens") != 512 or not isinstance(req.get("messages"), list)
                or not req["messages"] or req.get("chat_template_kwargs") != {"enable_thinking": False}
                or set(req) != {"model", "messages", "temperature", "max_tokens", "chat_template_kwargs"}):
            raise ValueError("Unexpected or duplicate fixed reader request")
        calls[qid] = req
    if set(calls) != eligible:
        raise ValueError("Missing fixed reader request")
    return calls


def evaluate(root, job):
    if not (root / "dual.json").is_file() or root.name != "test_only":
        raise ValueError("Dual development mode required")
    config = json.loads((root / "config.json").read_text())
    source = root / "test.jsonl"
    if (source.is_symlink() or Path(config["dev_path"]).resolve() != source.resolve()
            or hashlib.sha256(source.read_bytes()).hexdigest() != config["dev_sha256"]):
        raise ValueError("Development split changed")
    out = root / "jobs" / job
    if out.resolve().parent != (root / "jobs").resolve():
        raise ValueError("Invalid job")
    gold = list(rows(source))
    ids = {q["qid"] for q in gold}
    checked = out / "reader-input.jsonl"
    ev = list(rows(checked if checked.exists() else out / "evidence.jsonl"))
    if not len(ev) == len(gold) == len(ids) == config["dev_count"]:
        raise ValueError("Development denominator mismatch")
    evidence = {e["qid"]: e for e in ev}
    requests = requests_for(out / "gateway.jsonl", evidence, ids)
    sys.path.insert(0, config["upstream_root"])
    from multireader.contract import clean_answer
    from tasks.score import score
    tick = time.monotonic()
    with client() as http:
        def answer(q):
            key = q["qid"]
            row = evidence[key]
            pred = {"qid": key, "answer": "", "error": row.get("error"),
                    "over_budget": bool(row.get("over_budget"))}
            if key not in requests:
                return pred
            req = requests[key]
            start = time.monotonic()
            response = http.post("/v1/chat/completions", json=req)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]
            usage = data["usage"]
            if not isinstance(usage.get("completion_tokens"), int):
                raise RuntimeError("Invalid auxiliary usage")
            text = clean_answer(content["message"].get("content") or "")
            secs = time.monotonic() - start
            pred.update(answer=text, request_sha256=digest(req), latency=secs, usage=usage,
                        over_budget=secs > config["budget_seconds"] or usage["total_tokens"] > config["budget_tokens"])
            if not text:
                pred["error"] = "empty_generation"
            elif content["finish_reason"] == "length":
                pred["error"] = "truncated_generation"
            elif content["finish_reason"] != "stop":
                raise ValueError("Unexpected auxiliary finish reason")
            return pred

        temp = out / "auxiliary_predictions.jsonl.part"
        preds = {}
        with ThreadPoolExecutor(max_workers=4) as pool, temp.open("x") as f:
            for item in pool.map(answer, gold):
                preds[item["qid"]] = item
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            if set(preds) != ids or not sum(p.get("usage", {}).get("completion_tokens", 0) for p in preds.values()):
                raise RuntimeError("Auxiliary reader incomplete")
        temp.replace(out / "auxiliary_predictions.jsonl")
    result = score(config["task"], preds, gold)
    if result["n_invalid"] == len(gold):
        raise RuntimeError("All auxiliary answers invalid")
    result.update(model=MODEL, matched_requests=len(requests), question_sha256=config["dev_sha256"],
                  requests_sha256=digest(requests), elapsed_seconds=time.monotonic() - tick)
    dump(out / "auxiliary_scores.json", result)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "score":
        evaluate(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(2)
