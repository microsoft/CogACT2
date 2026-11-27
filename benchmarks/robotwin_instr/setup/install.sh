#!/usr/bin/env bash
# Install the bundled RoboTwin-Instr tasks and their pinned simulator.
set -euo pipefail
setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$setup_dir/../../.." && pwd)
runtime="$repo_root/outputs/robotwin-instr-release/runtime"
sources_only=0
sim_python=''
assets_cache=''
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime) runtime=$2; shift 2 ;;
    --sources-only) sources_only=1; shift ;;
    --sim-python) sim_python=$2; shift 2 ;;
    --assets-cache) assets_cache=$(realpath -m "$2"); shift 2 ;;
    -h|--help)
      echo 'Usage: install.sh [--runtime DIR] [--sources-only | --sim-python PYTHON] [--assets-cache DIR]'
      echo 'Default: prepare the RoboTwin Conda environment, system packages and simulator assets.'
      echo '--sim-python: reuse an already installed RoboTwin-Instr runtime; verify dependencies and pinned curobo.'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
runtime=$(realpath -m "$runtime")
python3 "$setup_dir/runtime.py" sources "$runtime"
if (( sources_only )); then exit 0; fi
if [[ -z "$sim_python" ]]; then
  bash "$setup_dir/install-simulator.sh" "$runtime/robotwin-instr/third_party/robotwin" "$assets_cache"
  sim_prefix=$(conda run -n RoboTwin python -c 'import sys; print(sys.prefix)')
  sim_python="$sim_prefix/bin/python"
fi
sim_prefix=$("$sim_python" -c 'import sys; print(sys.prefix)')
if [[ -e "$runtime/env-sim" || -L "$runtime/env-sim" ]]; then
  [[ $(readlink -f "$runtime/env-sim") == $(readlink -f "$sim_prefix") ]] || {
    echo 'env-sim already points to another environment; use a new runtime.' >&2; exit 1;
  }
else
  ln -s "$sim_prefix" "$runtime/env-sim"
fi
PYTHONNOUSERSITE=1 "$sim_python" "$setup_dir/runtime.py" check "$runtime"
echo "RoboTwin-Instr runtime ready: $runtime. Install/reuse the common model environment, then run smoke."
