#!/usr/bin/env bash
# Usage: bash benchmarks/libero/setup/install.sh [runtime-directory]
set -euo pipefail

# Keep the checkout, simulator environment and generated files under one runtime.
setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$setup_dir/../../.." && pwd)
runtime_dir=$(realpath -m "${1:-$repo_root/outputs/libero-release/runtime}")
conda_exe=${CONDA_EXE:-$(command -v conda || true)}

if [[ ! -x "$conda_exe" ]]; then
  echo 'Conda is required. Put conda on PATH or set CONDA_EXE.' >&2
  exit 1
fi
mkdir -p "$runtime_dir"

echo '[LIBERO 1/4] Check out and verify the pinned benchmark'
upstream_dir="$runtime_dir/LIBERO"
readarray -t source_pin < <(python3 - "$setup_dir/versions.json" <<'PYCODE'
import json, sys
pin = json.load(open(sys.argv[1]))
print(pin['url'])
print(pin['commit'])
PYCODE
)
upstream_url=${source_pin[0]}
upstream_commit=${source_pin[1]}

if [[ ! -e "$upstream_dir" ]]; then
  git clone "$upstream_url" "$upstream_dir"
  git -C "$upstream_dir" checkout --detach "$upstream_commit"
fi
if [[ $(git -C "$upstream_dir" rev-parse HEAD) != "$upstream_commit" ]]; then
  echo "Wrong LIBERO commit: $upstream_dir" >&2
  exit 1
fi
if [[ -n $(git -C "$upstream_dir" status --porcelain --untracked-files=normal) ]]; then
  echo "LIBERO must be clean: $upstream_dir" >&2
  exit 1
fi

echo '[LIBERO 2/4] Prepare the Python 3.8.13 simulator environment'
sim_env_dir="$runtime_dir/env-sim"
sim_python="$sim_env_dir/bin/python"
if [[ ! -x "$sim_python" ]]; then
  "$conda_exe" create -y -p "$sim_env_dir" python=3.8.13 pip
fi
"$sim_python" -c 'import sys; assert sys.version_info[:3] == (3, 8, 13), sys.version'

echo '[LIBERO 3/4] Install and verify simulator dependencies'
"$sim_python" -m pip install 'pip==24.0' 'setuptools==65.5.0' wheel
# Official README pipeline, with constraints only on transitive dependencies.
"$sim_python" -m pip install \
  -r "$upstream_dir/requirements.txt" \
  -c "$setup_dir/constraints.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$sim_python" -m pip install \
  torch torchvision torchaudio -c "$setup_dir/constraints.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$sim_python" -m pip install --no-deps -e "$upstream_dir"
"$sim_python" -m pip check

echo '[LIBERO 4/4] Write runtime paths outside the benchmark checkout'
# Keep generated configuration and unused dataset path outside the upstream checkout.
"$sim_python" - "$runtime_dir" <<'PY'
import sys
from pathlib import Path
import yaml

root = Path(sys.argv[1])
config = root / 'libero-config'
config.mkdir(exist_ok=True)
(root / 'datasets').mkdir(exist_ok=True)
benchmark = root / 'LIBERO/libero/libero'
paths = {
    'benchmark_root': benchmark,
    'bddl_files': benchmark / 'bddl_files',
    'init_states': benchmark / 'init_files',
    'assets': benchmark / 'assets',
    'datasets': root / 'datasets',
}
(config / 'config.yaml').write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
PY
echo "Simulator installed. Runtime: $runtime_dir"
