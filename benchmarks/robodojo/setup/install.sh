#!/usr/bin/env bash
# Install one pinned native RoboDojo runtime (or reuse its existing simulator).
set -euo pipefail
usage() { echo 'Usage: install.sh RUNTIME [--assets /path/to/Assets] [--sim-python /path/to/python]' >&2; }
[[ $# -ge 1 && $1 != --* ]] || { usage; exit 2; }
runtime=$(realpath -m "$1")
shift
assets=''
sim_python=''
while [[ $# -gt 0 ]]; do
  case "$1" in
    --assets) assets=$(realpath -e "$2"); shift 2 ;;
    --sim-python) sim_python=$2; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
pin() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])' "$here/versions.json" "$1" "$2"; }
checkout() {
  local key=$1 dest=$2 commit url
  commit=$(pin "$key" commit)
  url=$(pin "$key" url)
  if [[ ! -e "$dest/.git" ]]; then
    mkdir -p "$dest"
    git -C "$dest" init -q
    git -C "$dest" remote add origin "$url"
  fi
  if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dest" fetch --depth=1 origin "$commit"
    git -C "$dest" checkout --detach FETCH_HEAD
  fi
  [[ $(git -C "$dest" rev-parse HEAD) == "$commit" ]] || { echo "Expected $commit at $dest" >&2; exit 1; }
}
root="$runtime/RoboDojo"
checkout robodojo "$root"
git -C "$root" submodule update --init --recursive --depth=1 -- third_party/IsaacLab third_party/curobo
checkout xpolicylab "$root/XPolicyLab"

if [[ -z "$sim_python" && ! -x "$runtime/env-sim/bin/python" ]]; then
  conda_exe=${CONDA_EXE:-$(command -v conda || true)}
  [[ -x "$conda_exe" ]] || { echo 'Conda is required; set CONDA_EXE or provide --sim-python.' >&2; exit 1; }
  # Upstream activates its named RoboDojo environment. Scope the name to this runtime.
  export CONDA_ENVS_PATH="$runtime/envs"
  eval "$("$conda_exe" shell.bash hook)"
  if [[ ! -x "$runtime/envs/RoboDojo/bin/python" ]]; then
    conda create -y -n RoboDojo python=3.11 pip
  fi
  conda activate RoboDojo
  python -m pip install -r "$root/scripts/requirements.txt" 'opencv-python-headless==4.11.0.86' \
    pillow matplotlib 'scipy==1.15.3' scikit-learn 'numpy==1.26.0' \
    'requests==2.32.3' 'msgpack-numpy==0.4.8' 'pydantic==2.11.10' h5py PyYAML
  bash "$root/scripts/install.sh" --from isaacsim
  sim_python="$runtime/envs/RoboDojo/bin/python"
fi
if [[ -n "$sim_python" ]]; then
  prefix=$("$sim_python" -c 'import sys; assert sys.version_info[:2] == (3,11); print(sys.prefix)')
  if [[ ! -e "$runtime/env-sim" ]]; then ln -s "$prefix" "$runtime/env-sim"; fi
  [[ "$runtime/env-sim" -ef "$prefix" ]] || { echo 'env-sim selects a different Python prefix' >&2; exit 1; }
fi
sim_python="$runtime/env-sim/bin/python"
# The simulator keeps Isaac Sim's websockets. The XPolicyLab server runs in the
# evaluator process and needs the modern asyncio API.
"$sim_python" -m pip install --no-deps --upgrade --target "$runtime/ws-server" 'websockets==15.0.1'
# XPolicyLab's client uses pydantic v2 and msgpack from the simulator interpreter.
PYTHONPATH="$root:$root/XPolicyLab" "$sim_python" -c \
  'import requests; from isaaclab.app import AppLauncher; from curobo.batch_motion_planner import BatchMotionPlanner; from client_server.ws.model_client import WsModelClient'
PYTHONPATH="$runtime/ws-server:$root:$root/XPolicyLab" "$sim_python" -c \
  'from client_server.ws.model_server import PolicyServer; from XPolicyLab.policy.CogACT2.deploy import eval_one_episode'

if [[ -z "$assets" && -L "$root/Assets/Object" ]]; then
  assets=$(dirname -- "$(readlink "$root/Assets/Object")")
fi
if [[ -z "$assets" && -d "$root/Assets/Robots/x5" ]]; then
  assets="$root/Assets"
fi
if [[ -z "$assets" ]]; then
  "$sim_python" - "$(pin assets repo)" "$(pin assets revision)" "$runtime/download" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], allow_patterns=["Assets/**"], local_dir=sys.argv[3])
PY
  assets="$runtime/download/Assets"
fi
"$sim_python" "$here/prepare_assets.py" "$root" "$assets"
echo "RoboDojo runtime ready at $runtime"
