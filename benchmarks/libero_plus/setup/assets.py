"""Download and prepare the official Plus asset archive and runtime paths."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import zipfile
import yaml


SETUP_DIR = Path(__file__).resolve().parent


def prepare(root):
    root = Path(root).resolve()
    pin = json.loads((SETUP_DIR / "versions.json").read_text())["assets"]
    # 1. Download the pinned archive and verify size/hash before accepting it.
    download = root / 'downloads'
    download.mkdir(exist_ok=True)
    archive = download / pin['filename']
    partial = archive.with_suffix('.zip.partial')
    if not archive.exists():
        if not partial.exists() or partial.stat().st_size != pin['size']:
            url = 'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}'.format(**pin)
            subprocess.run(['curl', '-fL', '--retry', '3', '-o', str(partial), url], check=True)
        candidate = partial
    else:
        candidate = archive

    digest = hashlib.sha256()
    with candidate.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if candidate.stat().st_size != pin['size'] or digest.hexdigest() != pin['sha256']:
        raise RuntimeError('Official assets archive checksum mismatch: ' + str(candidate))
    if candidate == partial:
        partial.rename(archive)

    # 2. Reuse assets with a matching receipt, or extract through a staging directory.
    benchmark = root / 'LIBERO-plus/libero/libero'
    assets = benchmark / 'assets'
    receipt = root / 'assets.json'
    if receipt.exists():
        if json.loads(receipt.read_text()) != pin or not assets.is_dir():
            raise RuntimeError('Assets receipt mismatch; use a new runtime directory')
    else:
        if assets.exists():
            raise RuntimeError('Unverified assets directory exists; use a new runtime directory')
        with zipfile.ZipFile(archive) as zipped:
            # The official zip includes its producer's directory prefix. Strip only
            # that prefix; retain every path below assets without rewriting XML.
            entries = []
            for entry in zipped.infolist():
                parts = PurePosixPath(entry.filename).parts
                if 'assets' not in parts:
                    continue
                parts = parts[parts.index('assets') + 1:]
                if '..' in parts or entry.is_dir() or not parts:
                    continue
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError('Unexpected symlink in assets archive')
                entries.append((entry, Path(*parts)))
            required = sum(entry.file_size for entry, _ in entries)
            if not entries or shutil.disk_usage(root).free < required + 1024**3:
                raise RuntimeError('Insufficient space for assets (need %d bytes + 1 GiB)' % required)
            staging = root / 'assets-extract'
            if staging.exists():
                raise RuntimeError('Interrupted extraction at ' + str(staging) + '; remove it and rerun')
            staging.mkdir()
            for entry, relative in entries:
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(entry) as source, target.open('xb') as dest:
                    shutil.copyfileobj(source, dest)
            staging.rename(assets)
        receipt.write_text(json.dumps(pin, indent=2) + '\n')

    # 3. Write external path config. Assets use the upstream-documented, git-ignored
    # data directory because official object classes resolve it relative to code.
    config = root / 'libero-config'
    config.mkdir(exist_ok=True)
    (root / 'datasets').mkdir(exist_ok=True)
    paths = {
        'benchmark_root': benchmark,
        'bddl_files': benchmark / 'bddl_files',
        'init_states': benchmark / 'init_files',
        'assets': assets,
        'datasets': root / 'datasets',
    }
    (config / 'config.yaml').write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    prepare(parser.parse_args().runtime)
