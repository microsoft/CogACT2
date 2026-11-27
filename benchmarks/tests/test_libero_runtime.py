"""LIBERO runtime selection with real files/Git and stand-ins for native imports."""
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

SOURCES = {"libero": "LIBERO", "libero_plus": "LIBERO-plus", "libero_pro": "LIBERO-PRO"}


@contextmanager
def prepared_runtime(root, benchmark):
    public = importlib.import_module(f"benchmarks.{benchmark}.evaluate")
    package = root / SOURCES[benchmark] / "libero/libero"
    data = root / "perturbations" if benchmark == "libero_pro" else package
    paths = {"benchmark_root": package, "assets": package / "assets",
             "bddl_files": data / "bddl_files", "init_states": data / "init_files"}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    config = root / "libero-config/config.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump({key: str(path) for key, path in paths.items()}))
    wrapper = SimpleNamespace(glass_blur=SimpleNamespace(
        __code__=SimpleNamespace(co_filename=str(package / "envs/env_wrapper.py"))))
    native = SimpleNamespace(__file__=str(package / "__init__.py"))
    modules = {"libero": SimpleNamespace(libero=native), "libero.libero": native,
               "libero.libero.envs": SimpleNamespace(env_wrapper=wrapper)}
    with patch.dict(sys.modules, modules), patch.dict(os.environ):
        yield public


def commit_source(path):
    (path / "source.py").write_text("# reference simulator fixture\n")
    for args in (("init", "--quiet"), ("add", "source.py"),
                 ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                  "commit", "--quiet", "-m", "fixture")):
        subprocess.run(["git", "-C", str(path), *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


class LiberoRuntimeTests(unittest.TestCase):
    def test_archives_need_no_git_or_installation_receipts(self):
        for benchmark in SOURCES:
            with self.subTest(benchmark=benchmark), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                # An enclosing repository must not be mistaken for the benchmark.
                commit_source(root)
                with prepared_runtime(root, benchmark) as public:
                    identity = public.initialize_runtime(root)
                self.assertIsNone(identity["commit"])
                self.assertIsNone(identity["dirty"])
                self.assertEqual(identity["path"], str(root / SOURCES[benchmark]))
                self.assertFalse((root / "assets.json").exists())
                self.assertFalse((root / "installation.json").exists())

    def test_other_revisions_and_local_changes_are_recorded_without_rejection(self):
        for benchmark in SOURCES:
            with self.subTest(benchmark=benchmark), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with prepared_runtime(root, benchmark) as public:
                    source = root / SOURCES[benchmark]
                    commit = commit_source(source)
                    identity = public.initialize_runtime(root)
                    self.assertEqual(identity["commit"], commit)
                    self.assertFalse(identity["dirty"])
                    for name in ("notes.txt", "source.py"):
                        (source / name).write_text("local change\n")
                        identity = public.initialize_runtime(root)
                        self.assertEqual(identity["commit"], commit)
                        self.assertTrue(identity["dirty"])
                        if name == "notes.txt":
                            (source / name).unlink()

    def test_missing_data_wrong_paths_and_foreign_imports_still_fail(self):
        for benchmark in SOURCES:
            with self.subTest(benchmark=benchmark), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with prepared_runtime(root, benchmark) as public:
                    native = sys.modules["libero.libero"]
                    with patch.object(native, "__file__", "/another/runtime/libero/__init__.py"):
                        with self.assertRaisesRegex(RuntimeError, "Imported"):
                            public.initialize_runtime(root)
                    config = root / "libero-config/config.yaml"
                    values = yaml.safe_load(config.read_text())
                    original = config.read_text()
                    values["init_states"] = str(root)
                    config.write_text(yaml.safe_dump(values))
                    with self.assertRaisesRegex(RuntimeError, "path"):
                        public.initialize_runtime(root)
                    config.write_text(original)
                    Path(values["assets"]).rmdir()
                    with self.assertRaisesRegex(RuntimeError, "path"):
                        public.initialize_runtime(root)


if __name__ == "__main__":
    unittest.main()
