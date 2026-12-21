"""Offline regressions for missing native Codex dependencies and isolated judge launch."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if not BASH and os.name == "nt":
    candidate = Path("C:/Program Files/Git/bin/bash.exe")
    if candidate.exists():
        BASH = str(candidate)


@unittest.skipUnless(BASH, "Bash is required")
class JudgeRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in ("configs", "scripts", "harness/codex/bin", "software", "records"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        for name in ("sandbox.sh", "check_judge_runtime.sh"):
            (self.root / "scripts" / name).write_text(
                (ROOT / "scripts" / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
            )
        (self.root / "configs/pilot.env").write_text(
            'RECORDS_DIR=$RAGENG_ROOT/records\n'
            'SOFTWARE_DIR=$RAGENG_ROOT/software\nSANDBOX=none\n', encoding="utf-8"
        )
        self.env = os.environ.copy()
        root = str(self.root)
        if os.name == "nt":
            root = subprocess.check_output(
                [BASH, "-c", 'cygpath -u "$1"', "bash", root], text=True
            ).strip()
        self.env["RAGENG_ROOT"] = root

    def cli(self, body):
        path = self.root / "harness/codex/bin/codex"
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    def run_check(self):
        result = subprocess.run(
            [BASH, str(self.root / "scripts/check_judge_runtime.sh")],
            env=self.env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45
        )
        self.assertEqual(list((self.root / "records").iterdir()), [])
        return result

    def test_complete_runtime_and_clean_environment(self):
        self.env["OPENAI_API_KEY"] = "must-not-reach-offline-probe"
        self.cli('[ "$1" = --version ] && [ -z "${OPENAI_API_KEY:-}" ] && '
                 '[ -d "$CODEX_HOME" ] && echo "codex-cli test"\n')
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("codex-cli test", result.stdout)

    def test_missing_native_optional_package(self):
        self.cli('echo "Missing optional dependency @openai/codex-linux-x64" >&2\nexit 1\n')
        result = self.run_check()
        self.assertEqual(result.returncode, 3)
        self.assertIn("JUDGE_RUNTIME_FAILED", result.stderr)
        self.assertIn("codex-linux-x64", result.stderr)

    def test_missing_cli(self):
        self.assertEqual(self.run_check().returncode, 3)

    def test_dereferenced_launcher_copy_loses_relative_native_dependency(self):
        package = self.root / "harness/codex/lib/node_modules/@openai/codex"
        (package / "bin").mkdir(parents=True)
        (package / "native").write_text("fixture", encoding="utf-8")
        launcher = package / "bin/codex"
        launcher.write_text(
            '#!/bin/bash\nlocation=$(readlink -f "$0")\n'
            '[ -f "$(dirname "$location")/../native" ] || exit 1\n'
            'echo "codex-cli test"\n', encoding="utf-8", newline="\n"
        )
        launcher.chmod(0o755)
        entry = self.root / "harness/codex/bin/codex"
        try:
            entry.symlink_to("../lib/node_modules/@openai/codex/bin/codex")
        except OSError as error:
            self.skipTest(f"Host cannot create symlinks: {error}")
        self.assertEqual(self.run_check().returncode, 0)
        entry.unlink()
        shutil.copy2(launcher, entry)
        self.assertEqual(self.run_check().returncode, 3)

    def test_both_normal_and_recovery_entry_points_check_runtime(self):
        preflight = (ROOT / "scripts/preflight.sh").read_text(encoding="utf-8")
        judging = (ROOT / "judges/run_judges.sh").read_text(encoding="utf-8")
        self.assertIn('check judge_runtime bash "$RAGENG_ROOT/scripts/check_judge_runtime.sh"', preflight)
        self.assertLess(judging.index("check_judge_runtime.sh"), judging.index("source $RAGENG_ROOT/llm/"))


if __name__ == "__main__":
    unittest.main()
