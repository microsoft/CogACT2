#!/usr/bin/env bash
# Official LIBERO installation plus the LIBERO-plus package/dependencies/assets.
# Usage: bash benchmarks/libero_plus/setup/install.sh [runtime-directory]
set -euo pipefail

# Plus needs its own environment: both upstream packages import as "libero".
setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$setup_dir/../../.." && pwd)
runtime_dir=$(realpath -m "${1:-$repo_root/outputs/libero-plus-release/runtime}")
conda_exe=${CONDA_EXE:-$(command -v conda || true)}
if [[ ! -x "$conda_exe" ]]; then
  echo 'Conda is required; set CONDA_EXE or PATH.' >&2
  exit 1
fi
mkdir -p "$runtime_dir"

echo '[LIBERO-plus 1/5] Check out and verify the pinned benchmark'
upstream_dir="$runtime_dir/LIBERO-plus"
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
  echo "Wrong Plus commit: $upstream_dir" >&2
  exit 1
fi
if [[ -n $(git -C "$upstream_dir" status --porcelain --untracked-files=normal) ]]; then
  echo "Plus checkout must be clean: $upstream_dir" >&2
  exit 1
fi

echo '[LIBERO-plus 2/5] Prepare Python 3.8.13 and MagickWand'
sim_env_dir="$runtime_dir/env-sim"
sim_python="$sim_env_dir/bin/python"
if [[ ! -x "$sim_python" ]]; then
  "$conda_exe" create -y -p "$sim_env_dir" python=3.8.13 pip
fi

# Upstream requires MagickWand. Use a pinned environment-local ImageMagick
# when the host lacks it; this also works on machines without sudo access.
if ! ldconfig -p | grep 'libMagickWand' > /dev/null \
    && ! compgen -G "$sim_env_dir/lib/libMagickWand-7*.so*" > /dev/null; then
  "$conda_exe" install -y -p "$sim_env_dir" -c conda-forge 'python=3.8.13' 'imagemagick=7.1.1_47'
fi
"$sim_python" -c 'import sys; assert sys.version_info[:3] == (3, 8, 13), sys.version'

echo '[LIBERO-plus 3/5] Install and verify simulator dependencies'
"$sim_python" -m pip install 'pip==24.0' 'setuptools==65.5.0' wheel
"$sim_python" -m pip install \
  -r "$upstream_dir/requirements.txt" \
  -r "$upstream_dir/extra_requirements.txt" \
  -c "$setup_dir/constraints.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$sim_python" -m pip install \
  torch torchvision torchaudio -c "$setup_dir/constraints.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$sim_python" -m pip install --no-deps -e "$upstream_dir"
"$sim_python" -m pip check

echo '[LIBERO-plus 4/5] Verify official assets, extract them and write runtime paths'
"$sim_python" "$setup_dir/assets.py" "$runtime_dir"
echo '[LIBERO-plus 5/5] Check the checkout and import the official environment'
if [[ -n $(git -C "$upstream_dir" status --porcelain --untracked-files=normal) ]]; then
  echo "Plus checkout changed during setup: $upstream_dir" >&2
  exit 1
fi
MAGICK_HOME="$sim_env_dir" LIBERO_CONFIG_PATH="$runtime_dir/libero-config" \
  "$sim_python" -c \
  'from libero.libero.envs import env_wrapper; print("Official Plus imported:", env_wrapper.__file__)'
echo "Plus simulator installed: $runtime_dir"
