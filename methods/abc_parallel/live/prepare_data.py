"""Create deterministic public/test splits without changing source datasets."""
import argparse
import hashlib
import json
from pathlib import Path


TEST_COUNTS = {
    "qasper": 720,
    "musique": 2000,
    "multihop_rag": 400,
    "pubmedqa": 250,
    "nq_open": 2000,
    "hotpotqa": 2000,
    "fever": 2000,
    "webqsp": 600,
}
SEED = "abc-sealed-test-20261226"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Existing split differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def encode(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    )


def split(task, raw, test_count):
    rows = [json.loads(line) for line in raw.split(b"\n") if line.strip()]
    identities = [str(row["qid"]) for row in rows]
    if len(set(identities)) != len(rows) or len(rows) <= test_count:
        raise ValueError(f"Invalid source size or duplicate qids: {task}")
    groups = {}
    for row in rows:
        question = ' '.join(row['question'].casefold().split())
        groups.setdefault(question, []).append(str(row['qid']))
    ordered = sorted(groups, key=lambda question: digest(f'{SEED}/{task}/{question}'.encode()))
    test_ids = set()
    for question in ordered:
        test_ids.update(groups[question])
        if len(test_ids) >= test_count:
            break
    visible = [row for row in rows if str(row["qid"]) not in test_ids]
    test = [row for row in rows if str(row["qid"]) in test_ids]
    visible_data, test_data = encode(visible), encode(test)
    if not visible:
        raise ValueError(f"No visible training questions left: {task}")
    return visible_data, test_data, len(visible), len(test)


def prepare(source, destination):
    manifests = {}
    for task, test_count in TEST_COUNTS.items():
        public = source / task / "public"
        raw = (public / "train.jsonl").read_bytes()
        visible_data, test_data, n_visible, n_test = split(task, raw, test_count)
        visible_dir = destination / "data" / task / "public"
        test_dir = destination / "sealed" / task
        write_once(visible_dir / "train.jsonl", visible_data)
        write_once(test_dir / "test.jsonl", test_data)
        test_dir.chmod(0o700)
        (test_dir / "test.jsonl").chmod(0o600)
        corpus = visible_dir / "corpus"
        if not corpus.exists():
            corpus.symlink_to((public / "corpus").resolve(), target_is_directory=True)
        if corpus.resolve() != (public / "corpus").resolve():
            raise RuntimeError(f"Corpus mismatch: {task}")
        manifests[task] = {
            "source_count": n_visible + n_test,
            "visible_count": n_visible,
            "test_count": n_test,
            "source_sha256": digest(raw),
            "visible_sha256": digest(visible_data),
            "test_sha256": digest(test_data),
            "overlap_qids": 0,
            "overlap_normalized_questions": 0,
            "requested_test_count": test_count,
            "seed": SEED,
        }
    payload = (json.dumps(manifests, indent=2) + "\n").encode()
    write_once(destination / "jobs" / "split-manifest.json", payload)
    print(payload.decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
