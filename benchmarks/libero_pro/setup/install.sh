#!/usr/bin/env bash
# Usage: PYTHON=python3.11 bash benchmarks/libero_pro/setup/install.sh [runtime]
set -euo pipefail
setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$setup_dir/../../.." && pwd)
runtime=$(realpath -m "${1:-$repo_root/outputs/libero-pro-release/runtime}")
python=${PYTHON:-python3.11}
mkdir -p "$runtime"
readarray -t pin < <("$python" - "$setup_dir/versions.json" <<'PY'
import json, sys
pin = json.load(open(sys.argv[1]))
print(pin['url'])
print(pin['commit'])
PY
)
upstream="$runtime/LIBERO-PRO"
if [[ ! -e "$upstream" ]]; then
  git clone "${pin[0]}" "$upstream"
  git -C "$upstream" checkout --detach "${pin[1]}"
fi
[[ $(git -C "$upstream" rev-parse HEAD) == "${pin[1]}" && -z $(git -C "$upstream" status --porcelain) ]] || {
  echo 'LIBERO-PRO must be clean and at the pinned commit; use a new runtime.' >&2; exit 1;
}
sim_python="$runtime/env-sim/bin/python"
if [[ ! -x "$sim_python" ]]; then
  "$python" -m venv "$runtime/env-sim"
fi
"$sim_python" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
"$sim_python" -m pip install 'pip==24.0' 'setuptools==65.5.0' wheel
"$sim_python" -m pip install 'torch==2.1.0+cpu' 'torchvision==0.16.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
"$sim_python" -m pip install -r "$setup_dir/requirements.txt"
"$sim_python" -m pip install --no-deps -e "$upstream"
"$sim_python" -m pip check
"$sim_python" "$setup_dir/assets.py" "$runtime"
LIBERO_CONFIG_PATH="$runtime/libero-config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  "$sim_python" -c 'from libero.libero.envs import OffScreenRenderEnv; from libero.lifelong.utils import control_seed'
[[ -z $(git -C "$upstream" status --porcelain) ]] || { echo 'Upstream changed during setup' >&2; exit 1; }
echo "LIBERO-Pro simulator ready: $runtime"
