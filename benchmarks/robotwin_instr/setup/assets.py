"""Reuse RoboTwin asset directories while keeping the simulator checkout intact."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys
import tempfile


ASSET_DIRS = ("background_texture", "embodiments", "objects")


def link_cached_assets(assets, cache):
    links = {}
    for name in ASSET_DIRS:
        source = (cache / name).resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"Missing cached asset directory: {cache / name}")
        target = assets / name
        if target.resolve() != source:
            links[target] = source
    for source in links.values():
        if any(source.is_relative_to(target) for target in links):
            raise ValueError(f"Cache uses an asset directory that would be replaced: {source}")
    if not links:
        return

    backup = None
    with tempfile.TemporaryDirectory(dir=assets) as temp, ExitStack() as rollback:
        for target, source in links.items():
            name = target.name
            pending = Path(temp) / name
            pending.symlink_to(source, target_is_directory=True)
            if target.is_symlink():
                previous = Path(temp) / f"{name}.previous"
                previous.symlink_to(target.readlink())
                rollback.callback(previous.replace, target)
            elif target.exists():
                if backup is None:
                    backup = Path(tempfile.mkdtemp(prefix=".previous-assets-", dir=assets))
                    rollback.callback(backup.rmdir)
                    print(f"Saving existing local assets under assets/{backup.name}")
                target.rename(backup / name)
                rollback.callback((backup / name).rename, target)
            pending.replace(target)
            rollback.callback(target.unlink)
        rollback.pop_all()


def prepare_cached_assets(robotwin, cache=None):
    assets = robotwin / "assets"
    if cache is None and assets.is_dir() and not assets.is_symlink():
        return
    # Both source refresh and simulator installation can reach this layout.
    lock = os.open(robotwin.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if assets.is_symlink() or not assets.exists():
            # Older installers moved the tracked directory aside before symlinking it.
            backups = [path for path in robotwin.glob("assets.bak.*")
                       if path.suffix[1:].isdigit() and path.is_dir() and not path.is_symlink()]
            if len(backups) != 1:
                raise RuntimeError(f"Cannot identify the original assets.bak directory for {assets}")
            original = backups[0]
            if assets.is_symlink():
                old_cache = assets.readlink()
                link_cached_assets(original, cache or assets.resolve())
                assets.unlink()
                try:
                    original.rename(assets)
                except OSError:
                    assets.symlink_to(old_cache, target_is_directory=True)
                    raise
                return
            # Resume an interrupted migration after the old link was removed.
            original.rename(assets)
        if cache is not None:
            link_cached_assets(assets, cache)
    finally:
        os.close(lock)


if __name__ == "__main__":
    prepare_cached_assets(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
