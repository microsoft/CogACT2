"""Prepare and verify a local RoboTwin installation: sources, patches and assets."""
import argparse
import glob
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

SETUP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP_DIR.parents[2]))
from cogact.inference.provenance import sha256
from benchmarks.provenance import upstream_identity, verify_upstream, write_json

PINS = json.loads((SETUP_DIR / "versions.json").read_text())
SOURCES = {"robotwin": "RoboTwin", "xpolicylab": "XPolicyLab", "pytorch3d": "pytorch3d", "curobo": "curobo"}
PATCH_VERSIONS = {"sapien": "3.0.0b1", "mplib": "0.2.1"}


def checkout_sources(root):
    for name, folder in SOURCES.items():
        pin, path = PINS[name], root / folder
        if not path.exists():
            subprocess.run(["git", "clone", "--filter=blob:none", pin["url"], str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", pin["commit"]], check=True)
        verify_upstream(path, pin)


def patch_files():
    for relative, pin in PINS["official_patches"].items():
        package = relative.split("/")[0]
        dist = importlib.metadata.distribution(package)
        yield Path(dist.locate_file(relative)).resolve(), relative, pin, dist.version


def verify_official_patches():
    """Verify the installer's two transformations; also usable for explicit audits."""
    for path, relative, pin, version in patch_files():
        package = relative.split("/")[0]
        if version != PATCH_VERSIONS[package] or sha256(path) != pin["after_sha256"]:
            raise RuntimeError(f"Official dependency patch missing or changed: {relative} ({version})")


def apply_official_patches(root):
    receipt = []
    for path, relative, pin, version in patch_files():
        if version != PATCH_VERSIONS[relative.split("/")[0]]:
            raise RuntimeError(f"Unexpected dependency version for {relative}: {version}")
        current = sha256(path)
        if current not in (pin["before_sha256"], pin["after_sha256"]):
            raise RuntimeError(f"Unknown dependency source; refusing to patch {path}")
        if current == pin["before_sha256"]:
            content = path.read_text()
            if relative.startswith("sapien"):
                content, count = re.subn(r'("r")(\))( as)', r'\1, encoding="utf-8") as', content)
            else:
                content, count = re.subn(
                    r'(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)',
                    r'\1\3', content)
            if (count != pin["substitutions"]
                    or hashlib.sha256(content.encode()).hexdigest() != pin["after_sha256"]):
                raise RuntimeError(f"Official patch did not produce the expected file: {path}")
            path.write_text(content)
        receipt.append(dict(path=str(path), relative=relative, package_version=version, **pin))
    write_json(root / "official-patches.json", {
        "source": PINS["robotwin"], "script": "scripts/_install.sh", "files": receipt,
        "scope": "SAPIEN text encoding; mplib screw-plan failure condition. No custom CuRobo patch.",
    })


def download_archive(archive, url, identity):
    """Resume into a partial file and publish it only after checksum verification."""
    source = archive
    if not archive.exists():
        source = archive.with_suffix(".zip.partial")
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(source), url], check=True,
        )
    if source.stat().st_size != identity["size"] or sha256(source) != identity["sha256"]:
        raise RuntimeError(f"Asset checksum mismatch: {source}")
    if source != archive:
        source.rename(archive)


def install_assets(root):
    pin = PINS["assets"]
    target = root / "RoboTwin/assets"
    receipt = root / "assets.json"
    if receipt.exists():
        verify_assets(root)
        return
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=True)
    for name, identity in pin["archives"].items():
        archive = downloads / name
        url = f"https://huggingface.co/datasets/{pin['repo']}/resolve/{pin['revision']}/{name}"
        download_archive(archive, url, identity)
        with zipfile.ZipFile(archive) as zipped:
            required = sum(info.file_size for info in zipped.infolist())
            if shutil.disk_usage(root).free < required + 2 * 1024**3:
                raise RuntimeError("Insufficient disk space for official assets")
            for info in zipped.infolist():
                path = (target / info.filename).resolve()
                if (not path.is_relative_to(target.resolve())
                        or (info.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError(f"Unsafe archive member: {info.filename}")
            zipped.extractall(target)
    subprocess.run([sys.executable, "scripts/update_embodiment_config_path.py"],
                   cwd=root / "RoboTwin", stdin=subprocess.DEVNULL, check=True)
    record_assets(root)


def derived_assets(root):
    target = root / "RoboTwin/assets"
    # Record derived asset templates, not a source patch. Reject updater's partial failures.
    derived = {}
    # Match the official glob: __MACOSX resource forks are not YAML templates.
    for name in sorted(glob.glob(str(target / "embodiments/**/*_tmp.yml"), recursive=True)):
        template = Path(name)
        output = template.with_name(template.name.replace("_tmp.yml", ".yml"))
        expected = template.read_text()
        for placeholder in ("${ASSETS_PATH}", "$ASSETS_PATH"):
            expected = expected.replace(placeholder, str(root / "RoboTwin"))
        if output.read_text() != expected:
            raise RuntimeError(f"Asset template was not expanded correctly: {template}")
        derived[str(output.relative_to(target))] = sha256(output)
    if not derived:
        raise RuntimeError("No official embodiment templates found")
    return derived


def record_assets(root):
    """Keep only installation identity and generated path configs in the receipt."""
    write_json(root / "assets.json", dict(pin=PINS["assets"], derived=derived_assets(root)))


def verify_assets(root):
    """Check reusable installation metadata and generated configs without a full scan."""
    receipt = json.loads((root / "assets.json").read_text())
    if receipt["pin"] != PINS["assets"]:
        raise RuntimeError("Wrong asset revision")
    if derived_assets(root) != receipt["derived"]:
        raise RuntimeError("Generated asset configs changed since setup")
    return sha256(root / "assets.json")


def validate_runtime(root):
    """Check runtime imports/paths/assets and record source and asset identity."""
    root = Path(root).resolve()
    versions = {name: upstream_identity(root / folder, PINS[name]) for name, folder in SOURCES.items()}
    imports = {}
    for path, relative, _, _ in patch_files():
        module = importlib.import_module(relative[:-3].replace("/", "."))
        if Path(module.__file__).resolve() != path:
            raise RuntimeError(f"Imported dependency differs from the patched installation: {relative}")
        imports[relative] = str(path)
    import sapien
    import mplib
    import curobo
    import torch
    import warp
    import pytorch3d
    import client_server.ws
    for module in (sapien, mplib, curobo, torch, warp, pytorch3d, client_server.ws):
        imports[module.__name__] = str(Path(module.__file__).resolve())
    if not Path(curobo.__file__).resolve().is_relative_to(root / "curobo"):
        raise RuntimeError("Imported CuRobo is outside the pinned checkout")
    if not Path(client_server.ws.__file__).resolve().is_relative_to(root / "XPolicyLab"):
        raise RuntimeError("Imported XPL is outside the pinned checkout")
    assets = root / "RoboTwin/assets"
    for directory in ("embodiments", "objects", "background_texture"):
        if not (assets / directory).is_dir():
            raise RuntimeError(f"Missing official assets: {assets / directory}")
    if not any(assets.glob("embodiments/**/*.yml")):
        raise RuntimeError("Missing generated embodiment configs")
    return dict(versions=versions, imports=imports,
                assets_receipt=sha256(root / "assets.json") if (root / "assets.json").is_file() else None,
                patches_receipt=sha256(root / "official-patches.json") if (root / "official-patches.json").is_file() else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sources", "patches", "assets", "check"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    root = args.runtime.resolve()
    if args.stage == "check":
        validate_runtime(root)
        verify_official_patches()
    else:
        stages = {"sources": checkout_sources, "patches": apply_official_patches, "assets": install_assets}
        stages[args.stage](root)
