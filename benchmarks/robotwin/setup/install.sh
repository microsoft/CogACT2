#!/usr/bin/env bash
# Reproduce the pinned official installation stages without editing upstream.
# Usage: bash benchmarks/robotwin/setup/install.sh [runtime-directory]
set -euo pipefail

setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$setup_dir/../../.." && pwd)
runtime_dir=$(realpath -m "${1:-$repo_root/outputs/robotwin-release/runtime}")
conda_exe=${CONDA_EXE:-$(command -v conda || true)}
if [[ ! -x "$conda_exe" ]]; then
  echo 'Conda is required; set CONDA_EXE.' >&2
  exit 1
fi

# Isolate Python packages and caches; native extensions need the host CUDA toolkit.
export PYTHONNOUSERSITE=1
export PIP_CONFIG_FILE=/dev/null
export PIP_CACHE_DIR="$runtime_dir/pip-cache"
export CONDA_PKGS_DIRS="$runtime_dir/conda-pkgs"
export TMPDIR="$runtime_dir/tmp"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export MAX_JOBS=${MAX_JOBS:-4}
mkdir -p "$runtime_dir" "$TMPDIR"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo 'CUDA toolkit/nvcc is required for official native extensions.' >&2
  exit 1
fi

echo '[RoboTwin 1/6] Prepare the Python 3.10.19 simulator environment'
sim_env_dir="$runtime_dir/env-sim"
sim_python="$sim_env_dir/bin/python"
if [[ ! -x "$sim_python" ]]; then
  "$conda_exe" create -y -p "$sim_env_dir" --override-channels -c conda-forge python=3.10.19 pip
fi
export PATH="$sim_env_dir/bin:$PATH"
"$sim_python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 19)'

echo '[RoboTwin 2/6] Check out and verify the pinned sources'
# runtime.py reads source, patch and asset identities from versions.json.
"$sim_python" "$setup_dir/runtime.py" sources "$runtime_dir"

echo '[RoboTwin 3/6] Install PyTorch, simulator dependencies and XPolicyLab'
"$sim_python" -m pip install \
  pip==24.3.1 setuptools==69.5.1 setuptools_scm==8.1.0 wheel==0.45.1 ninja==1.11.1.3
"$sim_python" -m pip install \
  torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
"$sim_python" -m pip install \
  -r "$runtime_dir/RoboTwin/scripts/requirements.txt" \
  -c "$setup_dir/constraints.txt"
# Build against the already installed Torch/CUDA, following the official pipeline.
"$sim_python" -m pip install --no-build-isolation \
  "$runtime_dir/pytorch3d" -c "$setup_dir/constraints.txt"
"$sim_python" -m pip install --no-build-isolation \
  -e "$runtime_dir/XPolicyLab" -c "$setup_dir/constraints.txt"

echo '[RoboTwin 4/6] Apply official dependency patches and install CuRobo'
"$sim_python" "$setup_dir/runtime.py" patches "$runtime_dir"
"$sim_python" -m pip install --no-build-isolation \
  -e "$runtime_dir/curobo" -c "$setup_dir/constraints.txt"
"$sim_python" -m pip install \
  warp-lang==1.12.0 setuptools==69.5.1 -c "$setup_dir/constraints.txt"
"$sim_python" -m pip check

echo '[RoboTwin 5/6] Install and verify official assets'
"$sim_python" "$setup_dir/runtime.py" assets "$runtime_dir"

echo '[RoboTwin 6/6] Check installed runtime readiness'
"$sim_python" "$setup_dir/runtime.py" check "$runtime_dir"
echo "RoboTwin runtime installed: $runtime_dir. Run a smoke evaluation before accepting scores."
