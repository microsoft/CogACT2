"""Source, upstream and runtime identity for reproducible evaluations."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                   stderr=subprocess.PIPE).strip()


def upstream_identity(root, pin, *, include_dirty=False):
    """Record the selected checkout's actual revision without enforcing a pin."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing benchmark source directory: {root}")
    commit, dirty = None, None
    try:
        # A source archive can live inside another Git repository. Do not record
        # that parent's revision as the benchmark's identity.
        if (root / ".git").exists():
            commit = git(root, "rev-parse", "HEAD")
            if include_dirty:
                dirty = bool(git(root, "status", "--porcelain", "--untracked-files=normal"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    identity = dict(pin, commit=commit, path=str(root))
    if include_dirty:
        identity["dirty"] = dirty
    return identity


def verify_upstream(root, pin):
    """Check the benchmark version supplied by its adapter, without modifying it."""
    identity = upstream_identity(root, pin)
    if identity["commit"] != pin["commit"]:
        raise RuntimeError("Benchmark checkout does not match the pinned commit")
    if git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("Benchmark checkout is dirty; use a clean upstream checkout")
    return identity


def source_manifest(benchmark_dir):
    """Record checkout identity when available; source archives need no Git metadata."""
    root = Path(benchmark_dir).resolve().parents[1]
    try:
        return {"commit": git(root, "rev-parse", "HEAD"),
                "dirty": bool(git(root, "status", "--porcelain"))}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def hardware():
    """Collect optional GPU metadata without blocking inference or scoring."""
    try:
        value = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
            "--format=csv,noheader"], text=True, stderr=subprocess.PIPE, timeout=5).strip()
        if not value:
            raise ValueError("nvidia-smi returned no GPU information")
        return value
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"Warning: GPU hardware metadata unavailable: {exc}", file=sys.stderr)
        return None


def runtime_metadata(benchmark_dir, *packages):
    """Record key runtime versions without enumerating the installed environment."""
    import torch

    return {
        "source": source_manifest(benchmark_dir),
        "hardware": hardware(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
