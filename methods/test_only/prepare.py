"""Prepare a single fixed development holdout, strictly from the public train split."""
import json
import os
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "abc_parallel/live"))
from prepare_data import SEED, TEST_COUNTS as ABC_COUNTS, digest, split

TEST_COUNTS = {**ABC_COUNTS, "cwq": 2000}


def prepare(task, public, run, record):
    if task not in TEST_COUNTS or (public / "dev.jsonl").exists():
        raise ValueError("Expected a supported formal-v2 public train split without a separate dev")
    paired = os.environ.get("RAGENG_TEST_PAIRED", "0") == "1"
    if paired and os.environ.get("RAGENG_TEST_AUX", "0") != "1":
        raise ValueError("Paired comparisons require the auxiliary reader")
    raw = (public / "train.jsonl").read_bytes()
    visible, test, n_visible, n_test = split(task, raw, TEST_COUNTS[task])
    private = record / "test_only"
    private.mkdir(mode=0o700)
    (private / "test.jsonl").write_bytes(test)
    (private / "test.jsonl").chmod(0o400)
    if os.environ.get("RAGENG_TEST_AUX", "0") == "1":
        (private / "dual.json").write_text(json.dumps({
            "primary": "Qwen3.5-4B", "auxiliary": "Llama-3.2-1B-Instruct",
            "input": "replay fixed reader requests", "version": 1}) + "\n")
    dest = run / "task"
    (dest / "train.jsonl").write_bytes(visible)
    (dest / "test_client.py").write_bytes((HERE / "client.py").read_bytes())
    (dest / "test_client.py").chmod(0o444)
    launcher = '#!/bin/bash\nexec ' + shlex.quote(sys.executable) + ' -IB "$TASK_DIR/test_client.py" "$@"\n'
    if paired:
        (private / "paired.json").write_text(json.dumps({"version": 1}) + "\n")
        launcher = launcher.replace("#!/bin/bash\n", "#!/bin/bash\nexport RAGENG_TEST_PAIRED=1\n")
    (dest / "test").write_text(launcher)
    (dest / "test").chmod(0o555)
    split_info = dict(task=task, seed=SEED, test_count=n_test, visible_count=n_visible,
                      test_sha256=digest(test), visible_sha256=digest(visible), source_sha256=digest(raw))
    (private / "split.json").write_text(json.dumps(split_info, indent=2) + "\n")


if __name__ == "__main__":
    prepare(sys.argv[1], *map(Path, sys.argv[2:]))
