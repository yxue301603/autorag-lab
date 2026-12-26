#!/bin/bash
set -euo pipefail
source "$RAGENG_ROOT/configs/pilot.env"
source "$RAGENG_ROOT/scripts/sandbox.sh"
workspace=$1
scratch=$2
gateway=$3
mkdir -p "$scratch/tmp" "$workspace/.build-home"
SB_HOME=$workspace/.build-home
SB_PWD=$workspace
SB_GPU=1
SB_NET=host
SB_RW=("$workspace" "$scratch")
SB_RO=("$FOREST_TASK" "$RAGENG_ROOT/envs/rag-base" "$RAGENG_ROOT/envs/python" "$RAGENG_ROOT/envs/vllm")
SB_ENV=(PORT=$FOREST_BUILD_PORT HOME=$SB_HOME TMPDIR=$scratch/tmp PATH=$RAGENG_ROOT/envs/rag-base/bin:/usr/local/bin:/usr/bin:/bin
 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} TASK_DIR=$FOREST_TASK CORPUS_DIR=$FOREST_TASK/corpus WORKSPACE=$workspace
 LLM_BASE_URL=$gateway/v1 HF_ENDPOINT=${HF_MIRROR:-https://hf-mirror.com} HF_HOME=$workspace/.build-home/hf
 PIP_CACHE_DIR=$workspace/.build-home/pip PIP_INDEX_URL=$PIP_MIRROR LANG=C.UTF-8)
sandbox_exec bash -lc "$FOREST_COMMAND"
