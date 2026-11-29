"""Pinned simulator sources and evaluation records."""
import json
from pathlib import Path
import subprocess

from cogact.inference.provenance import git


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


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
