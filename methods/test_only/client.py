"""Agent-side client. Only this file and the launcher enter the task sandbox."""
import argparse
import json
import os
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate a copy of WORKSPACE on the development holdout")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("submit", "capacity"):
        p = actions.add_parser(action)
        if action == "submit":
            p.add_argument("label", help="short name, e.g. v0 or rerank-2")
        p.add_argument("--cpu", type=int, default=2)
        p.add_argument("--ram-mib", type=int, default=16384)
        p.add_argument("--gpu-mib", type=int, default=8192, help="retriever only, 0 for CPU retrieval")
    actions.add_parser("status").add_argument("id", nargs="?")
    actions.add_parser("wait").add_argument("id")
    request = vars(parser.parse_args())
    action = request["action"]
    if action == "wait":
        request["action"] = "status"
    row = query(request)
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
