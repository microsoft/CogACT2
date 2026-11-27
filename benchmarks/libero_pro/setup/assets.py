"""Prepare and verify the four published perturbations outside upstream source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

SETUP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP_DIR.parents[2]))
from benchmarks.inference.provenance import sha256


def asset_hashes():
    return json.loads((SETUP_DIR / "assets.json").read_text())


def verify_asset(path, expected):
    if not path.is_file() or sha256(path) != expected:
        raise ValueError("Missing or modified Pro asset: " + str(path))


def verify_assets(runtime):
    for relative, expected in asset_hashes().items():
        verify_asset(runtime / "perturbations" / relative, expected)


def prepare(runtime):
    import yaml

    pin = json.loads((SETUP_DIR / "versions.json").read_text())["dataset"]
    root = runtime / "perturbations"

    def download(item):
        relative, expected = item
        target = root / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".partial")
            url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/".format(**pin) + relative
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(partial), url], check=True)
            verify_asset(partial, expected)
            partial.replace(target)
        else:
            verify_asset(target, expected)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, asset_hashes().items()))
    upstream = runtime / "LIBERO-PRO/libero/libero"
    paths = {
        "benchmark_root": upstream,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": upstream / "assets",
        "datasets": runtime / "datasets",
    }
    paths["datasets"].mkdir(exist_ok=True)
    config = runtime / "libero-config"
    config.mkdir(exist_ok=True)
    (config / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
    print("Verified 320 files: 160 tasks, 16 cells, four perturbation dimensions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    prepare(parser.parse_args().runtime.resolve())
