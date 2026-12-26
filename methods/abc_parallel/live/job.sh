#!/bin/bash
set -eo pipefail
umask 077
source /etc/profile.d/modules_init.sh
module load gpu/v12.8.1
set -u
campaign=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$campaign"
task=$1
case "$task" in qasper|musique|multihop_rag|pubmedqa|nq_open|hotpotqa|fever|webqsp) ;; *) exit 2;; esac
export SOFTWARE_DIR="$campaign/software"
export RAGENG_ROOT="$campaign/bench" RAGENG_DATA_VERSION=formal-v2 RAGENG_EVAL_PROTOCOL=fixed-evidence-v1
case "$task" in qasper) port_base=23000;; musique) port_base=24000;; multihop_rag) port_base=25000;; pubmedqa) port_base=26000;; nq_open) port_base=23000;; hotpotqa) port_base=24000;; fever) port_base=25000;; webqsp) port_base=26000;; esac
if [[ -z "${RAGENG_PORT_LEASE_FILE:-}" ]]; then
 exec python3 -B "$RAGENG_ROOT/multireader/port_lease.py" --preferred "$port_base" -- bash "$campaign/live/job.sh" "$@"
fi
PYTHONPATH="$RAGENG_ROOT" python3 -B -c 'from multireader.port_lease import inherited_base; assert inherited_base() is not None'

export BUILD_SECONDS=21600 EVAL_SECONDS=14400 PYTHONDONTWRITEBYTECODE=1
export HF_MIRROR=https://hf-mirror.com
export XDG_CACHE_HOME="$campaign/cache/$task"
TMPDIR=$(mktemp -d "$campaign/tmp/$SLURM_JOB_ID-XXXXXX")
export TMPDIR
VLLM_RPC_BASE_PATH=$(mktemp -d "/WORK/PUBLIC/wangchaok_work/xueyue/.paper1214-XXXXXX")
export VLLM_RPC_BASE_PATH
printf '%s\n' "$VLLM_RPC_BASE_PATH" >"$campaign/jobs/$SLURM_JOB_ID.vllm-ipc"
mkdir -p "$XDG_CACHE_HOME"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
procs=()
cleanup() {
 for p in "${procs[@]}"; do kill "$p" 2>/dev/null || true; done
 rm -f -- "$TMPDIR/build.json" "$TMPDIR/judge.json"
}
trap cleanup EXIT
for role in build judge; do
 state="$TMPDIR/$role.json"
 python3 -B live/provider.py relay "$task" "$role" "$state" &
 procs+=("$!")
 while [[ ! -s "$state" ]]; do kill -0 "$!"; sleep .2; done
 port=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["port"])' "$state")
 cap=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["token"])' "$state")
 if [[ $role == build ]]; then export VT_BUILD_URL="http://127.0.0.1:$port" VT_BUILD_CAP="$cap"; else export VT_JUDGE_URL="http://127.0.0.1:$port" VT_JUDGE_CAP="$cap"; fi
done
export VT_RELAYS_READY=1
bash "$RAGENG_ROOT/scripts/check_judge_runtime.sh"
bash "$RAGENG_ROOT/slurm/run.sbatch" "$@"
