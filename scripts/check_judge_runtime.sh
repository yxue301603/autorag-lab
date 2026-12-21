#!/usr/bin/env bash
# Offline launch check in the judge's filesystem/environment, including native dependencies.
set -euo pipefail
source "${RAGENG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/configs/pilot.env"
source "$RAGENG_ROOT/scripts/sandbox.sh"

mkdir -p "$RECORDS_DIR"
probe=$(mktemp -d "$RECORDS_DIR/.judge-runtime.XXXXXX")
trap 'rm -rf -- "$probe"' EXIT
mkdir -p "$probe/.home/.codex" "$probe/.home/tmp"
SB_HOME=$probe/.home
SB_PWD=$probe
SB_GPU=0
SB_NET=host
SB_RW=("$probe")
SB_RO=("$RAGENG_ROOT/harness" "$SOFTWARE_DIR")
SB_ENV=("PATH=$RAGENG_ROOT/harness/codex/bin:$SOFTWARE_DIR/node/bin:/usr/local/bin:/usr/bin:/bin"
        "HOME=$SB_HOME" "TMPDIR=$SB_HOME/tmp" "CODEX_HOME=$SB_HOME/.codex" LANG=C.UTF-8 TERM=dumb)
# An executable npm launcher can still be missing its platform-specific native package.
# Use the exact judge path, so a working system-wide Codex cannot hide a broken deployment.
if ! sandbox_exec timeout -s TERM -k 5 30 "$RAGENG_ROOT/harness/codex/bin/codex" --version; then
  echo 'JUDGE_RUNTIME_FAILED: install the complete Codex runtime on the target Linux platform with scripts/install_codex.sh, then rerun this check.' >&2
  exit 3
fi
