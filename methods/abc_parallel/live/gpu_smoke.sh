#!/bin/bash
set -eo pipefail
source /etc/profile.d/modules_init.sh
module load gpu/v12.8.1
set -u
campaign=$(cd "$(dirname "$0")/.." && pwd -P)
export RAGENG_ROOT="$campaign/bench" PYTHONPATH="$campaign/bench"
if [[ -z "${RAGENG_PORT_LEASE_FILE:-}" ]]; then
 exec python3 -B "$RAGENG_ROOT/multireader/port_lease.py" --preferred 23000 -- bash "$0"
fi
export TMPDIR="$campaign/tmp/smoke" VLLM_RPC_BASE_PATH="/tmp/arag-smoke-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$VLLM_RPC_BASE_PATH"
[[ "$SLURM_JOB_ID" = 1466839 ]]
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = GPU-4c5c2a5b-ffda-3b69-f64f-b8cf58f27186 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
source "$RAGENG_ROOT/configs/pilot.env"
export VLLM_PORT
source "$RAGENG_ROOT/scripts/services.sh"
svc_init "$campaign/jobs/gpu-smoke/build"
trap svc_stop EXIT
start_vllm
wait_http "http://127.0.0.1:$VLLM_PORT/health" 900
export SMOKE_PHASE=build
"$VLLM_PY" "$campaign/live/smoke_request.py"
"$VLLM_PY" "$campaign/live/sealed_smoke.py"
svc_stop
SVC_PIDS=()
sleep 10
"$VLLM_PY" "$campaign/live/smoke_hidden.py"
