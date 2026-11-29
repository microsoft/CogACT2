"""Small archives exercise public setup without downloads or environment installs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from cogact.inference.provenance import sha256
from benchmarks.libero_plus.setup import assets
from benchmarks.robotwin_instr.setup.assets import ASSET_DIRS, prepare_cached_assets

BENCHMARKS = Path(__file__).resolve().parents[1]


class SetupTests(unittest.TestCase):
    def test_public_cli_and_client_import_with_only_the_cogact_source(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "cogact").symlink_to(BENCHMARKS.parent / "cogact", target_is_directory=True)
            # -E -S excludes PYTHONPATH and site-packages, including simulator and model dependencies.
            help_text = subprocess.check_output(
                [sys.executable, "-E", "-S", "-c",
                 "from cogact.inference.client import ModelClient, encode_image\n"
                 "from cogact.inference.serve import main\n"
                 "main(['--help'])"],
                cwd=temp, text=True,
            )
        self.assertIn("cogact-infer", help_text)
        self.assertIn("--checkpoint", help_text)
        self.assertNotIn("--protocol", help_text)

    def test_setup_directory_resolves_the_shared_cogact_package(self):
        source_root = BENCHMARKS.parent
        location = subprocess.check_output(
            [sys.executable, "-c", "import cogact; print(cogact.__file__)"],
            cwd=BENCHMARKS / "inference",
            env={**os.environ, "PYTHONPATH": str(source_root)},
            text=True,
        )
        self.assertEqual(Path(location.strip()), source_root / "cogact" / "__init__.py")

    def prepare_archive(self, root):
        (root / "LIBERO-plus/libero/libero").mkdir(parents=True)
        (root / "downloads").mkdir()
        archive = root / "downloads/assets.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("producer/assets/objects/model.xml", "<fixture/>")
        pin = dict(repo="fixture", revision="fixed", filename="assets.zip", size=archive.stat().st_size, sha256=sha256(archive))
        setup = root / "setup"
        setup.mkdir()
        (setup / "versions.json").write_text(json.dumps({"assets": pin}))
        return setup, pin

    def test_plus_extraction_preserves_bytes_receipt_and_paths_on_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            setup, pin = self.prepare_archive(root)
            with patch.object(assets, "SETUP_DIR", setup), patch.object(assets.subprocess, "run") as download:
                assets.prepare(root)
                receipt = json.loads((root / "assets.json").read_text())
                self.assertEqual(receipt, pin)
                model = root / "LIBERO-plus/libero/libero/assets/objects/model.xml"
                self.assertEqual(model.read_text(), "<fixture/>")
                first = model.stat().st_mtime_ns
                assets.prepare(root)
                self.assertEqual(model.stat().st_mtime_ns, first)
                config = yaml.safe_load((root / "libero-config/config.yaml").read_text())
                self.assertEqual(Path(config["assets"]), model.parent.parent)
                self.assertFalse((root / "assets-extract").exists())
                download.assert_not_called()

    def test_plus_rejects_corrupted_archive_and_mismatched_receipt(self):
        for change in ("archive", "receipt"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                setup, pin = self.prepare_archive(root)
                with patch.object(assets, "SETUP_DIR", setup):
                    if change == "archive":
                        (root / "downloads/assets.zip").write_bytes(b"bad archive")
                    else:
                        assets.prepare(root)
                        (root / "assets.json").write_text("{}")
                    with self.assertRaisesRegex(RuntimeError, "checksum mismatch|receipt mismatch"):
                        assets.prepare(root)

    def test_libero_plus_constraints_resolve_shared_torch_and_local_noise_versions(self):
        from pip._internal.network.session import PipSession
        from pip._internal.req.req_file import parse_requirements
        with PipSession() as session:
            rows = list(parse_requirements(str(BENCHMARKS / "libero_plus/setup/constraints.txt"),
                                           session=session, constraint=True))
        pins = dict(row.requirement.split("==") for row in rows)
        self.assertEqual(pins["torch"], "1.11.0+cu113")
        self.assertEqual(pins["torchvision"], "0.12.0+cu113")
        self.assertEqual(pins["torchaudio"], "0.11.0+cu113")
        self.assertEqual(pins["scikit-image"], "0.21.0")
        self.assertEqual(len(pins), 11)

    def test_public_runtime_cli_does_not_create_internal_baselines(self):
        with tempfile.TemporaryDirectory() as temp:
            for benchmark in ("robotwin", "robotwin_instr"):
                for stage in ("record", "verify"):
                    result = subprocess.run([sys.executable, str(BENCHMARKS / benchmark / "setup/runtime.py"), stage, temp],
                                            cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    self.assertEqual(result.returncode, 2)
            self.assertFalse((Path(temp) / "installation.json").exists())

    def test_instr_asset_cache_keeps_tracked_files_and_migrates_old_installs(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as temp:
                robotwin = Path(temp) / "RoboTwin"
                tracked = robotwin / "assets"
                tracked.mkdir(parents=True)
                (tracked / "_download.py").write_text("# tracked\n")
                (robotwin / ".gitignore").write_text("assets/*\n!assets/_download.py\n")
                subprocess.run(["git", "init", "-q", str(robotwin)], check=True)
                subprocess.run(["git", "add", "."], cwd=robotwin, check=True)
                subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                                "commit", "-qm", "fixture"], cwd=robotwin, check=True)
                cache = Path(temp) / "cache"
                for name in ASSET_DIRS:
                    (cache / name).mkdir(parents=True)
                (tracked / "objects").mkdir()
                (tracked / "objects/local.txt").write_text("existing asset")
                if legacy:
                    tracked.rename(robotwin / "assets.bak.123")
                    tracked.symlink_to(cache)
                    prepare_cached_assets(robotwin)
                prepare_cached_assets(robotwin, cache)
                prepare_cached_assets(robotwin, cache)
                self.assertFalse(tracked.is_symlink())
                self.assertTrue(all((tracked / n).samefile(cache / n) for n in ASSET_DIRS))
                self.assertEqual([p.read_text() for p in tracked.glob(".previous-assets-*/objects/local.txt")],
                                 ["existing asset"])
                status = subprocess.check_output(["git", "status", "--porcelain"], cwd=robotwin)
                self.assertEqual(status, b"")

    def test_instr_cache_switch_restores_existing_assets_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            robotwin = Path(temp) / "RoboTwin"
            tracked = robotwin / "assets"
            (tracked / "embodiments").mkdir(parents=True)
            (tracked / "embodiments/local.yml").write_text("local")
            (tracked / "background_texture").symlink_to("../textures")
            cache = Path(temp) / "cache"
            for name in ASSET_DIRS:
                (cache / name).mkdir(parents=True)
            replace = Path.replace

            def fail_last_link(path, target):
                if target == tracked / "objects":
                    raise OSError("cannot install link")
                return replace(path, target)

            with patch.object(Path, "replace", fail_last_link), self.assertRaisesRegex(OSError, "cannot install"):
                prepare_cached_assets(robotwin, cache)
            self.assertEqual((tracked / "background_texture").readlink(), Path("../textures"))
            self.assertEqual((tracked / "embodiments/local.yml").read_text(), "local")
            self.assertEqual({p.name for p in tracked.iterdir()}, {"background_texture", "embodiments"})


if __name__ == "__main__":
    unittest.main()
