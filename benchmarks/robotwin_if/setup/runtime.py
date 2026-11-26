"""Prepare the pinned RoboTwin-Instr sources and task bridge and check simulator readiness."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.robotwin_if import protocol
from benchmarks.robotwin_if.task_suite.scripts import _task_bridge
from benchmarks.inference.provenance import git, sha256, upstream_identity

TASK_SUITE_DIR = Path(__file__).resolve().parents[1] / "task_suite"


def bridge_files():
    """Files installed beside RoboTwin so its task links survive moving the release."""
    return [Path("LICENSE"), Path("scripts/_task_bridge.py"), Path("scripts/runtime_pins.json"),
            *(path.relative_to(TASK_SUITE_DIR) for path, _ in _task_bridge.desired_links(TASK_SUITE_DIR))]


def changed_bridge_file(root):
    for relative in bridge_files():
        installed = root / relative
        if not installed.is_file() or installed.read_bytes() != (TASK_SUITE_DIR / relative).read_bytes():
            return relative
    return None


def install_bridge_files(root):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        for relative in bridge_files():
            target = root / relative
            source = TASK_SUITE_DIR / relative
            if not target.is_symlink() and target.is_file() and target.read_bytes() == source.read_bytes():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = Path(temp) / target.name
            shutil.copyfile(source, pending)
            pending.replace(target)


def source_paths(runtime):
    runtime = Path(runtime).resolve()
    robotwin = runtime / "robotwin-if/third_party/robotwin"
    return {"robotwin_if": runtime / "task_suite", "robotwin": robotwin, "curobo": robotwin / "envs/curobo"}


def _check_bridge(paths):
    root = paths["robotwin_if"]
    # Upstream --check takes a nonblocking exclusive lock on the RoboTwin dir.
    # Installation/audit callers sharing a runtime must wait their turn. Normal
    # evaluator startup only reads task links. Use a separate lock outside
    # upstream repos; closing releases it even when the audit fails.
    with (root.parent / ".robotwin-if-bridge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([sys.executable, str(root / "scripts/_task_bridge.py"), "bridge",
                        "--robotwin-dir", str(paths["robotwin"]), "--check"],
                       check=True, stdout=subprocess.PIPE, text=True)


def initialize_runtime(runtime):
    """Check task links and record the selected simulator and RoboTwin-Instr sources."""
    paths = source_paths(runtime)
    root = paths["robotwin_if"]
    if not root.is_dir():
        raise RuntimeError("Missing installed IF task suite; run setup/install.sh --sources-only")
    versions = {name: upstream_identity(path, protocol.PINS[name]) for name, path in paths.items()}
    for source, relative in _task_bridge.desired_links(root):
        target = paths["robotwin"] / relative
        if not source.is_file() or not target.is_symlink() or target.resolve() != source.resolve():
            raise RuntimeError(f"Missing or foreign IF task bridge: {target}; run setup/install.sh")
    # Attribute installed RoboTwin-Instr files to the vendored revision only
    # when they match this release's source.
    identity = versions["robotwin_if"]
    identity["distribution"] = "bundled"
    if changed_bridge_file(root) is None:
        identity["upstream_commit"] = protocol.PINS["robotwin_if"]["commit"]
    return versions


def verify_sources(runtime, bridge=True):
    """Strict source checks for installation and explicit reproducibility audits."""
    paths = source_paths(runtime)
    root = paths["robotwin_if"]
    pins = json.loads((TASK_SUITE_DIR / "scripts/runtime_pins.json").read_text())
    if any(pins[name] != protocol.PINS[name]["commit"] for name in ("robotwin", "curobo")):
        raise RuntimeError("Bundled IF simulator revisions differ from the release pins")
    changed = changed_bridge_file(root)
    if changed is not None:
        raise RuntimeError(f"Installed IF source differs from the release: {root / changed}")
    allowed_links = {str(relative) for _, relative in _task_bridge.desired_links()}
    versions = {}
    for name, path in paths.items():
        pin = protocol.PINS[name]
        if name == "robotwin_if":
            versions[name] = dict(pin, commit=None, upstream_commit=pin["commit"],
                                  distribution="bundled", path=str(path))
            continue
        if git(path, "rev-parse", "HEAD") != pin["commit"]:
            raise RuntimeError(f"Wrong {name} revision: expected {pin['commit']}")
        # Official setup adds ignored assets and bridge links. Tracked benchmark
        # code must stay unchanged; nested repositories are verified individually.
        if git(path, "diff", "HEAD", "--ignore-submodules=dirty", "--"):
            raise RuntimeError(f"Modified upstream source: {path}")
        untracked = set(git(path, "ls-files", "--others", "--exclude-standard").splitlines())
        if untracked - (allowed_links if name == "robotwin" else set()):
            raise RuntimeError(f"Unexpected untracked upstream files: {path}")
        versions[name] = dict(pin, path=str(path))
    if bridge:
        _check_bridge(paths)
    return versions


def checkout(path, pin):
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            pending = Path(temp) / "checkout"
            subprocess.run(["git", "init", "-q", str(pending)], check=True)
            git(pending, "remote", "add", "origin", pin["url"])
            subprocess.run(["git", "-C", str(pending), "fetch", "--depth=1", "origin", pin["commit"]], check=True)
            git(pending, "checkout", "--detach", pin["commit"])
            pending.rename(path)
    if not (path / ".git").exists() or git(path, "rev-parse", "HEAD") != pin["commit"]:
        raise RuntimeError(f"Expected {pin['commit']} at {path}")


def prepare_sources(runtime):
    paths = source_paths(runtime)
    root = paths["robotwin_if"]
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / ".robotwin-if-bridge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install_bridge_files(root)
        for name in ("robotwin", "curobo"):
            checkout(paths[name], protocol.PINS[name])
        verify_sources(runtime, bridge=False)
        subprocess.run([sys.executable, str(root / "scripts/_task_bridge.py"), "bridge",
                        "--robotwin-dir", str(paths["robotwin"]),
                        "--previous-source", str(root.parent / "robotwin-if")], check=True)
    _check_bridge(paths)


def validate_runtime(runtime):
    """Check runtime imports/paths/assets and record source and asset identity."""
    versions = initialize_runtime(runtime)
    paths = source_paths(runtime)
    import curobo
    if not Path(curobo.__file__).resolve().is_relative_to(paths["curobo"]):
        raise RuntimeError("Installed curobo must come from this pinned runtime")
    # The RoboTwin-Instr installer applies the same two official dependency fixes as RoboTwin.
    from benchmarks.robotwin.setup.runtime import patch_files
    patches = {}
    for path, relative, _, version in patch_files():
        patches[relative] = dict(version=version, sha256=sha256(path))
    assets = paths["robotwin"] / "assets"
    for directory in ("embodiments", "objects", "background_texture"):
        if not (assets / directory).is_dir():
            raise RuntimeError(f"Missing official assets: {assets / directory}")
    configs = {str(path.relative_to(assets)): sha256(path)
               for path in sorted(assets.glob("embodiments/**/*.yml"))}
    if not configs:
        raise RuntimeError("Missing generated embodiment configs")
    return dict(versions=versions, patches=patches, embodiment_configs=configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sources", "check"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    if args.stage == "sources":
        prepare_sources(args.runtime)
    else:
        validate_runtime(args.runtime)
        from benchmarks.robotwin.setup.runtime import verify_official_patches
        verify_official_patches()
