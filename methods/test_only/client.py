"""Agent-side client. Only this file and the launcher enter the task sandbox."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import socket
import sys
import time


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
        actions.add_parser("verify", help="compare current file contents with an evaluated snapshot").add_argument("id")
    request = vars(parser.parse_args())
    action = request["action"]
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
