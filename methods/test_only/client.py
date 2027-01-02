"""Agent-side client. Only this file and the launcher enter the task sandbox."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import socket
import sys
import time
import unicodedata


def query(request):
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(15)
        connection.connect(os.environ["TEST_SOCKET"])
        connection.sendall(json.dumps(request).encode() + b"\n")
        with connection.makefile("rb") as stream:
            response = json.loads(stream.readline())
    if "error" in response:
        raise SystemExit(response["error"])
    return response


def empty_model_files(root):
    """Spot broken copies before submitting. Inspect only local file metadata."""
    def fail(exc):
        raise exc

    for folder, _, names, fd in os.fwalk(root, follow_symlinks=False, onerror=fail):
        for name in names:
            if not (name in {"config.json", "tokenizer.json", "tokenizer_config.json"}
                    or name.endswith(".safetensors")
                    or (name.startswith("pytorch_model") and name.endswith(".bin"))):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and info.st_size == 0:
                yield (Path(folder) / name).relative_to(root).as_posix()


def check_model_copy(strict):
    try:
        empty = sorted(empty_model_files(Path(os.environ["WORKSPACE"])))
    except (KeyError, OSError) as exc:
        message = f"Could not inspect local model files ({type(exc).__name__}). Check WORKSPACE and retry."
    else:
        if not empty:
            return
        message = (f"Found {len(empty)} zero-byte model file(s) in WORKSPACE: "
                   f"{json.dumps(empty[:8])}. Check the copy exit status and restore the files from a verified backup.")
    if strict:
        raise SystemExit(f"Test was not submitted. {message}")
    print(f"Warning: {message}", file=sys.stderr)


def words(value):
    return " " + " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold())) + " "


def visible_evidence(task_dir, stream, expected=None):
    """Diagnose local self_check results, never sending records to the test controller."""
    task = json.loads((task_dir / "task.json").read_text())["name"]
    lexical = task in {"cwq", "webqsp", "musique", "nq_open"}
    visible = {}
    with (task_dir / "train.jsonl").open() as source:
        for line in source:
            item = json.loads(line)
            qid = item["qid"]
            if not isinstance(qid, str) or not qid or qid in visible:
                raise ValueError("invalid train ID")
            visible[qid] = (item.get("supporting_doc_ids", []), item.get("answers", []))
    seen = set()
    failures = empty = length = chars = over_chars = 0
    support_n = first_four = full = 0
    lexical_n = first_two = anywhere = 0
    for line in stream:
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["qid"]
        if qid not in visible or qid in seen:
            raise ValueError("unknown or duplicate evidence ID")
        seen.add(qid)
        docs, answers = visible[qid]
        if row.get("error") or row.get("over_budget"):
            failures += 1
            passages = []
        else:
            passages = row["passages"]
            if not isinstance(passages, list) or len(passages) > 256 or any(
                not isinstance(p, dict) or not isinstance(p.get("doc_id"), str)
                or not p["doc_id"] or not isinstance(p.get("text"), str) or not p["text"].strip()
                or not isinstance(p.get("title", ""), str)
                for p in passages
            ):
                raise ValueError("invalid passages")
            empty += not passages
        length += len(passages)
        chars += sum(len(p["text"]) for p in passages)
        over_chars += sum(len(p["text"]) + len(p.get("title", "")) + 16 for p in passages) > 32000
        if docs:
            if not isinstance(docs, list) or any(not isinstance(d, str) or not d for d in docs):
                raise ValueError("invalid supporting documents")
            ids = [p["doc_id"] for p in passages]
            support_n += 1
            first_four += set(docs).issubset(ids[:4])
            full += set(docs).issubset(ids)
        if lexical:
            if not isinstance(answers, list) or any(not isinstance(a, str) for a in answers):
                raise ValueError("invalid visible answers")
            choices = {words(a) for a in answers if a.strip()} - {"  "}
            if choices:
                lexical_n += 1
                for pos, passage in enumerate(passages):
                    title, body = words(passage.get("title", "")), words(passage["text"])
                    if any(choice in title or choice in body for choice in choices):
                        first_two += pos < 2
                        anywhere += 1
                        break
    n = len(seen)
    if not n or (expected is not None and n != expected):
        raise ValueError("unexpected sample size")
    out = dict(scope="visible_train_only", stage="raw_retrieval", n=n, failed_or_over_budget=failures,
               empty=empty, above_packing_char_budget=over_chars,
               sample_sha256=hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest(),
               mean_passages=length / n, mean_text_chars=chars / n)
    if support_n:
        out["all_support_docs"] = dict(n=support_n, first_four=first_four / support_n, all=full / support_n)
    if lexical_n:
        out["answer_mention"] = dict(n=lexical_n, first_two=first_two / lexical_n, all=anywhere / lexical_n)
    return out


def workspace_digest(root):
    """Hash file contents in the Agent sandbox, never on host paths supplied over the socket."""
    def fail(exc):
        raise exc

    def inventory():
        files = {}
        for folder, dirs, names, fd in os.fwalk(root, follow_symlinks=False, onerror=fail):
            for name in dirs + names:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    continue
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("non-regular workspace entry")
                rel = (Path(folder) / name).relative_to(root).as_posix()
                files[rel] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return files

    before = inventory()
    if "submission/start.sh" not in before:
        raise ValueError("missing entry point")
    files = {}
    for rel, meta in before.items():
        h = hashlib.sha256()
        with (root / rel).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        files[rel] = dict(bytes=meta[2], sha256=h.hexdigest())
    if inventory() != before:
        raise ValueError("workspace changed while hashing")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a copy of WORKSPACE on the development holdout")
    paired = os.environ.get("RAGENG_TEST_PAIRED") == "1"
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("submit", "capacity"):
        p = actions.add_parser(action)
        if action == "submit":
            p.add_argument("label", help="short name, e.g. v0 or rerank-2")
            if paired:
                p.add_argument("--check-model-files", action="store_true",
                               help="stop locally on zero-byte model files or a failed file check")
        p.add_argument("--cpu", type=int, default=2)
        p.add_argument("--ram-mib", type=int, default=16384)
        p.add_argument("--gpu-mib", type=int, default=8192, help="retriever only, 0 for CPU retrieval")
    actions.add_parser("status").add_argument("id", nargs="?")
    actions.add_parser("wait").add_argument("id")
    if paired:
        actions.add_parser("shortlist", help="summarize distinct high-scoring snapshots")
        compare = actions.add_parser("compare", help="candidate minus reference on the same development questions")
        compare.add_argument("reference")
        compare.add_argument("candidate")
        compare.add_argument("--snapshot-mean", action="store_true", default=argparse.SUPPRESS,
                             help="pair per-question means over all valid repeats, matching shortlist")
        evidence = actions.add_parser("evidence", help="check visible train self_check evidence.jsonl from stdin")
        evidence.add_argument("--expected", type=int, help="require exactly this many distinct training questions")
        actions.add_parser("verify", help="compare current file contents with an evaluated snapshot").add_argument("id")
    request = vars(parser.parse_args())
    action = request["action"]
    if action == "evidence":
        try:
            report = visible_evidence(Path(os.environ["TASK_DIR"]), sys.stdin, request["expected"])
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            raise SystemExit("Check evidence.jsonl, unique visible train IDs and expected sample size") from None
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if paired and action == "submit":
        check_model_copy(request.pop("check_model_files"))
    if action in ("wait", "verify"):
        request["action"] = "status"
    row = query(request)
    if action == "verify":
        if row["state"] != "valid":
            raise SystemExit("Verify requires a valid test")
        try:
            digest = workspace_digest(Path(os.environ["WORKSPACE"]))
        except (OSError, ValueError) as exc:
            raise SystemExit("Check workspace files and stop edits before retrying verify") from exc
        verified = digest == row["sha256"]
        print(json.dumps(dict(id=row["id"], files_match=verified)))
        if not verified:
            raise SystemExit(1)
        return
    if action in ("submit", "wait"):
        # A successful submit guarantees that no more reads of WORKSPACE are needed.
        busy = {"copying"} if action == "submit" else {"copying", "queued", "running"}
        if row["state"] in busy:
            print("{} {} (use status for progress)".format(row["id"], row["state"]), file=sys.stderr)
        while row["state"] in busy:
            time.sleep(0.25 if row["state"] == "copying" else 2)
            row = query({"action": "status", "id": row["id"]})
    print(json.dumps(row, indent=2, allow_nan=False))
    if action in ("submit", "wait") and row["state"] not in {"valid", "queued", "running"}:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit("Test controller unavailable ({})".format(type(error).__name__)) from None
