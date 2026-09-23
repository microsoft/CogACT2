#!/usr/bin/env bash
set -euo pipefail

echo "python: $(command -v python)"

if ! python -c 'import importlib.util as u,sys; sys.exit(0 if all(u.find_spec(m) for m in ("torch","hydra")) else 1)' 2>/dev/null; then
    echo "❌ $(command -v python) has no torch/hydra — activate the right conda env first."
    echo "   available: $(ls /opt/conda/envs 2>/dev/null | tr '\n' ' ')"
    exit 1
fi

CONFIG_DIR=${1:-"configs"}
CONFIG_FILE=${2:-"cogact_v4.yaml"}
EXTRA_ARGS=("${@:3}")

echo "CONFIG_DIR: $CONFIG_DIR"
echo "CONFIG_FILE: $CONFIG_FILE"
echo "EXTRA_ARGS: ${EXTRA_ARGS[*]}"

export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_LEVEL=NVL
export NCCL_LAUNCH_TIMEOUT=6000000
export NCCL_SOCKET_TIMEOUT=3600
export NCCL_TIMEOUT=3600
export OMP_NUM_THREADS=1
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:-131072}

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
else
    if command -v nvidia-smi >/dev/null 2>&1; then
        NGPU=$(nvidia-smi -L | wc -l)
    else
        NGPU=0
    fi
fi

NNODE=${NODE_COUNT:-1}
TORCH_RUN_PARAMS=""
if [ $NNODE -eq 1 ]; then
  TORCH_RUN_PARAMS="--standalone"
else 
  TORCH_RUN_PARAMS="--master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} --node_rank=${NODE_RANK}"
fi

echo "TORCH_RUN_PARAMS: $TORCH_RUN_PARAMS"
echo "NNODE: $NNODE"
echo "NGPU: $NGPU"

torchrun --nnodes $NNODE --nproc-per-node $NGPU $TORCH_RUN_PARAMS \
    cogact/training/train.py \
    --config-path=$CONFIG_DIR \
    --config-name=$CONFIG_FILE \
    "${EXTRA_ARGS[@]}"
