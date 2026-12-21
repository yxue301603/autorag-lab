"""Verify pinned upstream files and documented runtime patches without network access."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "docs/baseline-alignment.json").read_text(encoding="utf-8"))
    failures = []
    patches = manifest.get("runtime_patches", {})
    for name, expected in manifest["upstream_files_lf_sha256"].items():
        expected = patches.get(name, {}).get("sha256", expected)
        path = root / name
        if not path.is_file():
            failures.append(name)
            continue
        actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            failures.append(name)
    if failures:
        raise SystemExit("Upstream content mismatch: " + ", ".join(failures))
    print(f"Verified {len(manifest['upstream_files_lf_sha256'])} pinned files at {manifest['upstream_commit']} "
          f"with {len(patches)} documented runtime patches")


if __name__ == "__main__":
    main()
