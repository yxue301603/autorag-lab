"""Capture a complete development workspace without sharing writable inodes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "abc_parallel/live"))
from version_queue import atomic_json, manifest


def inventory(root):
    def failed(exc):
        raise exc

    info = {}
    for folder, dirs, files, fd in os.fwalk(root, onerror=failed, follow_symlinks=False):
        for name in dirs + files:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                raise ValueError("Only directories and regular files may be tested")
            relative = (Path(folder) / name).relative_to(root).as_posix()
            info[relative] = (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
    return info


def capture(source, root, job):
    path = root / "snapshots" / job
    before = inventory(source)
    if "submission/start.sh" not in before or not (source / "submission/start.sh").is_file():
        raise ValueError("Missing submission/start.sh")
    if sys.platform == "linux":
        subprocess.run(["cp", "-a", "--reflink=auto", "--", source, path], check=True)
    else:  # local macOS tests
        shutil.copytree(source, path, symlinks=True)
    if inventory(source) != before:
        raise ValueError("Workspace changed while copying")
    copied = inventory(path)
    # Some parallel filesystems leave owner-write set on freshly populated
    # read-only directories. Restore those modes on this private copy only.
    for key, original in before.items():
        if (stat.S_ISDIR(original[2]) and key in copied
                and copied[key][2] == (original[2] | stat.S_IWUSR) != original[2]):
            os.chmod(path / key, stat.S_IMODE(original[2]), follow_symlinks=False)
    copied = inventory(path)
    if copied.keys() != before.keys() or any(
            copied[k][2] != v[2] or (stat.S_ISREG(v[2]) and copied[k][3] != v[3])
            for k, v in before.items()):
        raise ValueError("Incomplete copy")
    files = manifest(path)
    if len(files) != sum(stat.S_ISREG(v[2]) for v in before.values()):
        raise ValueError("Incomplete manifest")
    atomic_json(path.with_suffix(".manifest.json"), files)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    source, root, job = sys.argv[1:]
    digest = capture(Path(source), Path(root), job)
    atomic_json(Path(root) / "jobs" / job / "captured.json", {"sha256": digest})
