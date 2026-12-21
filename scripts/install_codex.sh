#!/usr/bin/env bash
# Run on the target Linux platform. The default is the pinned paper CLI version.
set -euo pipefail
version=${1:-0.162.1}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][a-zA-Z0-9.-]+)?$ ]] || { echo 'Expected an exact Codex version' >&2; exit 2; }
[ "$(uname -s)" = Linux ] || { echo 'Run this installer on the target Linux host' >&2; exit 2; }
source "${RAGENG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/configs/pilot.env"
export PATH="$SOFTWARE_DIR/node/bin:$PATH"
# npm selects the native package for this OS/CPU. Explicitly retain optional dependencies.
npm install --global --prefix "$RAGENG_ROOT/harness/codex" --include=optional "@openai/codex@$version"
"$RAGENG_ROOT/harness/codex/bin/codex" --version
bash "$RAGENG_ROOT/scripts/check_judge_runtime.sh"
