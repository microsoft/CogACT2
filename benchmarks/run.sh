#!/usr/bin/env bash
# Start one benchmark, own its model server, and clean up all owned processes.
set -euo pipefail
benchmarks_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$benchmarks_dir/.." && pwd)
benchmark=${1:-}
[[ "$benchmark" == libero || "$benchmark" == libero_plus || "$benchmark" == libero_pro || "$benchmark" == robotwin || "$benchmark" == robotwin-instr || "$benchmark" == robodojo ]] || {
  echo 'Usage: run.sh libero|libero_plus|libero_pro|robotwin|robotwin-instr|robodojo smoke|evaluate --checkpoint DIR|REPO_ID|HF_URL --output DIR [options]' >&2
  exit 2
}
shift
benchmark_module=${benchmark//-/_}
benchmark_dir="$benchmarks_dir/$benchmark_module"
runtime="$repo_root/outputs/${benchmark//_/-}-release/runtime"
mode=${1:-}
[[ "$mode" == smoke || "$mode" == evaluate ]] || { echo 'Usage: run.sh libero|libero_plus|libero_pro|robotwin|robotwin-instr|robodojo smoke|evaluate --checkpoint DIR|REPO_ID|HF_URL --output DIR [--runtime DIR] [--model-runtime DIR] [--gpu ID] [--port N] [--sim-workers N] [--fp32] [--trim-condition-padding] [--inference-preset MODE] [--max-batch-size N] [--batch-wait-ms MS] [evaluation options]' >&2; exit 2; }
shift
model_runtime=''
checkpoint=''
output=''
gpu=0
port=5600
eval_args=()
model_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime) runtime=$2; shift 2 ;;
    --model-runtime) model_runtime=$2; shift 2 ;;
    --checkpoint) checkpoint=$2; shift 2 ;;
    --output) output=$2; shift 2 ;;
    --gpu) gpu=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --fp32|--trim-condition-padding) model_args+=("$1"); shift ;;
    --inference-preset|--max-batch-size|--batch-wait-ms) model_args+=("$1" "$2"); shift 2 ;;
    *) eval_args+=("$1"); shift ;;
  esac
done
[[ -n "$checkpoint" && -n "$output" ]] || { echo '--checkpoint and --output are required' >&2; exit 2; }
[[ ! -e "$output" ]] || { echo "Output already exists: $output" >&2; exit 1; }
model_python="${model_runtime:-$runtime}/env-model/bin/python"
active_env=${VIRTUAL_ENV:-${CONDA_PREFIX:-}}
if [[ -z "$model_runtime" && ! -x "$model_python" && -n "$active_env" ]]; then
  model_python="$active_env/bin/python"
fi
sim_python="$runtime/env-sim/bin/python"
[[ -x "$model_python" ]] || {
  echo 'Activate the CogACT inference environment or pass --model-runtime DIR containing env-model/bin/python.' >&2
  exit 1
}
[[ -x "$sim_python" ]] || {
  echo "Run this benchmark's setup/install.sh for $runtime" >&2
  exit 1
}
"$model_python" - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
PY
mkdir -p "$(dirname -- "$output")"
# Keep CPU preprocessing from oversubscribing the host as sim count increases.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
# RoboTwin's Vulkan/CUDA planners must see the same single selected GPU.
sim_env=("MUJOCO_EGL_DEVICE_ID=$gpu")
if [[ "$benchmark" == robotwin || "$benchmark" == robotwin-instr ]]; then
  sim_env=("CUDA_VISIBLE_DEVICES=$gpu" "PYTHONNOUSERSITE=1")
fi
if [[ "$benchmark" == robotwin-instr ]]; then
  # RoboTwin-Instr reads Unicode instructions using the default encoding.
  # Enable UTF-8 even when the simulator runs under an ASCII locale.
  sim_env+=("PYTHONUTF8=1")
fi
if [[ "$benchmark" == robodojo ]]; then
  gpu=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  sim_env=("CUDA_VISIBLE_DEVICES=$gpu" "ROBODOJO_GPU=$gpu" "PYTHONNOUSERSITE=1")
  # Kit and vulkaninfo must enumerate the same NVIDIA devices.
  if [[ -z "${VK_DRIVER_FILES:-}${VK_ICD_FILENAMES:-}" ]]; then
    for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do
      if [[ -f "$icd" ]]; then sim_env+=("VK_DRIVER_FILES=$icd" "VK_ICD_FILENAMES=$icd"); break; fi
    done
  fi
fi
model_server=${COGACT_MODEL_SERVER:-$benchmarks_dir/serve.py}
CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$model_python" "$model_server" \
  --protocol "benchmarks.$benchmark_module.protocol" \
  --checkpoint "$checkpoint" --port "$port" "${model_args[@]}" > "${output}.server.log" 2>&1 &
server_pid=$!
eval_pid=''
cleanup() {
  # The evaluator has its own process group, including any spawned sims.
  if [[ -n "$eval_pid" ]]; then
    kill -- -"$eval_pid" 2>/dev/null || true
    wait "$eval_pid" 2>/dev/null || true
  fi
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
deadline=$((SECONDS + 900))
until curl --fail --silent "http://127.0.0.1:$port/config" > /dev/null; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Model failed to start. See ${output}.server.log" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "Model startup timed out. See ${output}.server.log" >&2
    exit 1
  fi
  sleep 2
done
env "${sim_env[@]}" PYTHONUNBUFFERED=1 setsid "$sim_python" "$benchmark_dir/evaluate.py" "$mode" \
  --runtime "$runtime" --output "$output" --server "http://127.0.0.1:$port" "${eval_args[@]}" \
  > "${output}.eval.log" 2>&1 &
eval_pid=$!
echo "Evaluation log: ${output}.eval.log"
wait "$eval_pid"
"$sim_python" "$benchmark_dir/summarize.py" "$output/manifest.json" | tee "$output/summary.json"
