#!/usr/bin/env bash
# Prepare one fresh DeepSeek Harness run for the three-task baseline.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: bash scripts/prepare_baseline.sh RUN_ID qasper|musique|multihop_rag" >&2
  exit 2
fi
run_id=$1
task=$2
case "$run_id" in
  ''|*[!a-zA-Z0-9_-]*) echo "RUN_ID must contain letters, numbers, underscores or hyphens" >&2; exit 2 ;;
esac
case "$task" in
  qasper|musique|multihop_rag) ;;
  *) echo "Unsupported baseline task: $task" >&2; exit 2 ;;
esac

export RAGENG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RAGENG_DATA_VERSION=formal-v2
export RAGENG_EVAL_PROTOCOL=fixed-evidence-v1
export BUILD_SECONDS=21600
export EVAL_SECONDS=14400

# The official entry point rejects an existing run and starts an empty workspace.
bash "$RAGENG_ROOT/scripts/new_run.sh" "$run_id" "$task"
printf 'Prepared %s. Submit from this shell after choosing your authorized partition:\n' "$run_id"
printf 'export RAGENG_ROOT=%q\n' "$RAGENG_ROOT"
printf 'export RAGENG_DATA_VERSION=formal-v2 RAGENG_EVAL_PROTOCOL=fixed-evidence-v1 BUILD_SECONDS=21600 EVAL_SECONDS=14400\n'
printf 'sbatch -p YOUR_PARTITION --gres=gpu:1 --cpus-per-task=12 --mem=240G --time=12:00:00 %q %q dsh-deepseek-reprompt\n' \
  "$RAGENG_ROOT/slurm/run.sbatch" "$run_id"
