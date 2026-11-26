"""Small archives exercise public setup without downloads or environment installs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from benchmarks.inference.provenance import sha256
from benchmarks.libero_plus.setup import assets

BENCHMARKS = Path(__file__).resolve().parents[1]


class SetupTests(unittest.TestCase):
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
            for benchmark in ("robotwin", "robotwin_if"):
                for stage in ("record", "verify"):
                    result = subprocess.run([sys.executable, str(BENCHMARKS / benchmark / "setup/runtime.py"), stage, temp],
                                            cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    self.assertEqual(result.returncode, 2)
            self.assertFalse((Path(temp) / "installation.json").exists())


if __name__ == "__main__":
    unittest.main()
