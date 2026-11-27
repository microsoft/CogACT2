#!/usr/bin/env bash
# Usage: bash benchmarks/inference/setup-model.sh RUNTIME_DIRECTORY
set -euo pipefail
[[ $# -eq 1 ]] || { echo 'Usage: setup-model.sh RUNTIME_DIRECTORY' >&2; exit 2; }
common_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$common_dir/../.." && pwd)
runtime=$(realpath -m "$1")
conda_exe=${CONDA_EXE:-$(command -v conda || true)}
[[ -x "$conda_exe" ]] || { echo 'Conda is required; set CONDA_EXE or PATH.' >&2; exit 1; }
mkdir -p "$runtime"
prefix="$runtime/env-model"
if [[ ! -x "$prefix/bin/python" ]]; then
  "$conda_exe" create -y -p "$prefix" python=3.10 pip
fi
"$prefix/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,10), sys.version'
"$prefix/bin/python" -m pip install 'pip==24.0' 'setuptools==65.5.0' wheel
"$prefix/bin/python" -m pip install -r "$common_dir/model-requirements.txt"
"$prefix/bin/python" -m pip check
PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" "$prefix/bin/python" -c 'from benchmarks.inference.cogact.inference.model_inference_batch import CogACTService; print("CogACT import OK")'
echo "Model environment installed: $prefix"
