"""Checkpoint hashes and source, hardware and runtime metadata."""
import hashlib
import importlib.metadata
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


def source_manifest(source_dir):
    """Record checkout identity when available; source archives need no Git metadata."""
    root = Path(source_dir).resolve().parent.parent
    if not (root / ".git").exists():
        return {"commit": None, "dirty": None}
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


def runtime_metadata(source_dir, *packages):
    """Record key runtime versions without enumerating the installed environment."""
    import torch

    return {
        "source": source_manifest(source_dir),
        "hardware": hardware(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
