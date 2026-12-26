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


def restore_modes(path, before, copied):
    """Normalize permission drift only inside a complete, independent copy."""
    if copied.keys() != before.keys():
        raise ValueError("Incomplete copy: directory entries differ")
    # Check every entry before the first chmod. A hard link back to the source
    # would change the live workspace even if the copy appeared identical.
    source_ids = {entry[:2] for entry in before.values()}
    pending = []
    for key, original in before.items():
        current = copied[key]
        mode = original[2]
        if current[:2] in source_ids:
            raise ValueError("Copy aliases workspace")
        if (stat.S_IFMT(mode) != stat.S_IFMT(current[2])
                or (stat.S_ISREG(mode) and original[3] != current[3])):
            raise ValueError("Incomplete copy: file type or size differs")
        if current[2] != mode:
            # Never grant special executable bits on a private copy.
            if stat.S_ISREG(mode) and mode & (stat.S_ISUID | stat.S_ISGID):
                raise ValueError("Unsupported executable mode")
            pending.append((key, stat.S_IMODE(mode)))
    # Some shared filesystems strip group/other permissions even with cp -a,
    # or add owner-write on populated directories. Restore children first.
    for key, mode in sorted(pending, key=lambda item: item[0].count("/"), reverse=True):
        os.chmod(path / key, mode, follow_symlinks=False)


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
    restore_modes(path, before, copied)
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
