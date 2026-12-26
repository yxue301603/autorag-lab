# Sourced by the build service launcher only for a dual-reader split.
start_auxiliary() {
  local aux_dir model
  model="$RAGENG_ROOT/models/Llama-3.2-1B-Instruct"
  [ -r "$model/config.json" ] || { echo 'Missing auxiliary model'; return 1; }
  aux_dir=$(mktemp -d /tmp/rag-aux-XXXXXXXX) || return 1
  chmod 700 "$aux_dir" || return 1
  export RAGENG_AUX_SOCKET="$aux_dir/reader.sock"
  # This endpoint is not mounted in any agent or candidate sandbox.
  supervise auxiliary env PATH="$RAGENG_ROOT/envs/vllm/bin:$PATH" \
    VLLM_RPC_BASE_PATH="$aux_dir" TMPDIR="$aux_dir" \
    "$RAGENG_ROOT/envs/vllm/bin/vllm" serve "$model" --uds "$RAGENG_AUX_SOCKET" \
    --served-model-name generator --dtype bfloat16 --max-model-len 32768 \
    --max-num-seqs 8 --gpu-memory-utilization 0.14 --generation-config vllm --enforce-eager
  "$VLLM_PY" -B "$RAGENG_ROOT/methods/test_only/auxiliary.py" check "$model" "$REC/test_only" || return 1
  echo "AUXILIARY_READY Llama-3.2-1B-Instruct"
}
