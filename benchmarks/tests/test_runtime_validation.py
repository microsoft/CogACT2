"""Public runtime readiness and evidence, without native simulators or GPUs."""
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import sys
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cogact.inference import provenance
from benchmarks import provenance as benchmark_provenance
from benchmarks.robotwin.setup import runtime as xpl
from benchmarks.robotwin_instr.setup import runtime as instr_runtime


def distributions(packages):
    return [SimpleNamespace(metadata={"Name": name}, version=version) for name, version in packages.items()]


@contextmanager
def installed_runtime(root, public, packages=None):
    """Keep filesystem/receipt checks real; stand in for native imports and Git."""
    packages = dict({"numpy": "1.26.4", "sapien": "3.0.0b1", "mplib": "0.2.1",
                     "unrelated-tool": "1.0"}, **(packages or {}))
    with ExitStack() as stack:
        stack.enter_context(patch.object(provenance.importlib.metadata, "distributions",
                                        side_effect=lambda: distributions(packages)))
        patch_file = root / "planner.py"
        patch_file.write_text("official patch fixture\n")
        pin = {"after_sha256": provenance.sha256(patch_file)}
        stack.enter_context(patch.object(xpl, "patch_files", return_value=[
            (patch_file, "mplib/planner.py", pin, "0.2.1")]))
        modules = {"mplib.planner": SimpleNamespace(__file__=str(patch_file))}
        if public is xpl:
            stack.enter_context(patch.object(xpl, "upstream_identity", return_value={"commit": "actual"}))
            assets = root / "RoboTwin/assets/embodiments/test"
            assets.mkdir(parents=True)
            for directory in ("objects", "background_texture"):
                (root / "RoboTwin/assets" / directory).mkdir()
            (assets / "config_tmp.yml").write_text("path: ${ASSETS_PATH}/robot.urdf\n")
            (assets / "config.yml").write_text(f"path: {root}/RoboTwin/robot.urdf\n")
            xpl.record_assets(root)
            (root / "official-patches.json").write_text("{}")
            for name in ("sapien", "mplib", "curobo", "torch", "warp", "pytorch3d", "client_server.ws"):
                folder = root / ("XPolicyLab" if name == "client_server.ws" else name)
                modules[name] = SimpleNamespace(__file__=str(folder / "__init__.py"), __name__=name)
            modules["client_server"] = SimpleNamespace(ws=modules["client_server.ws"])
            modules["mplib"].planner = modules["mplib.planner"]
        else:
            stack.enter_context(patch.object(instr_runtime, "initialize_runtime", return_value={"robotwin": "actual"}))
            paths = instr_runtime.source_paths(root)
            for directory in ("embodiments", "objects", "background_texture"):
                (paths["robotwin"] / "assets" / directory).mkdir(parents=True)
            (paths["robotwin"] / "assets/embodiments/config.yml").write_text("generated fixture\n")
            modules["curobo"] = SimpleNamespace(__file__=str(paths["curobo"] / "__init__.py"))
        stack.enter_context(patch.dict("sys.modules", modules))
        benchmark_provenance.write_json(root / "installation.json", public.validate_runtime(root))
        yield packages


class RuntimeValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_public_readiness_does_not_enumerate_packages_or_rewrite_baselines(self):
        for public in (xpl, instr_runtime):
            with self.subTest(benchmark=public.__name__), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with installed_runtime(root, public) as packages:
                    baseline = (root / "installation.json").read_bytes()
                    packages["new-debugger"] = "2.0"
                    packages["unrelated-tool"] = "1.1"
                    with patch.object(provenance.importlib.metadata, "distributions",
                                      side_effect=AssertionError("Full inventory is not public startup")):
                        current = public.validate_runtime(root)
                    self.assertNotIn("packages", current)
                    self.assertEqual((root / "installation.json").read_bytes(), baseline)

    def test_key_versions_are_recorded_without_a_full_inventory_or_version_gate(self):
        torch = SimpleNamespace(__version__="fixture", version=SimpleNamespace(cuda="fixture"))
        with patch.dict("sys.modules", torch=torch), \
                patch.object(provenance, "source_manifest", return_value={}), \
                patch.object(provenance, "hardware", return_value="fixture"), \
                patch.object(provenance.importlib.metadata, "version", return_value="2.0.0") as version, \
                patch.object(provenance.importlib.metadata, "distributions",
                             side_effect=AssertionError("Full inventory is not public metadata")):
            metadata = provenance.runtime_metadata(self.root, "numpy")
        self.assertEqual(metadata["packages"], {"numpy": "2.0.0"})
        version.assert_called_once_with("numpy")

    def test_hardware_query_failures_keep_other_runtime_metadata(self):
        errors = (FileNotFoundError("nvidia-smi"), PermissionError("nvidia-smi"),
                  subprocess.CalledProcessError(1, ["nvidia-smi"]),
                  subprocess.TimeoutExpired(["nvidia-smi"], 5))
        torch = SimpleNamespace(__version__="fixture-torch", version=SimpleNamespace(cuda="fixture-cuda"))
        for error in errors:
            stderr = io.StringIO()
            with self.subTest(error=type(error).__name__), redirect_stderr(stderr), \
                    patch.dict("sys.modules", torch=torch), \
                    patch.object(provenance, "source_manifest", return_value={"commit": "fixture"}), \
                    patch.object(provenance.importlib.metadata, "version", return_value="1.26.4"), \
                    patch.object(provenance.subprocess, "check_output", side_effect=error) as query:
                metadata = provenance.runtime_metadata(self.root, "numpy")
            self.assertIsNone(metadata["hardware"])
            self.assertEqual(metadata["torch"], "fixture-torch")
            self.assertEqual(metadata["cuda"], "fixture-cuda")
            self.assertEqual(metadata["packages"], {"numpy": "1.26.4"})
            self.assertIn("GPU hardware metadata unavailable", stderr.getvalue())
            self.assertEqual(query.call_args.kwargs["timeout"], 5)

    def test_hardware_query_preserves_successful_output_and_marks_empty_output_unknown(self):
        value = "0, NVIDIA A100, GPU-fixture, 560, 81920 MiB"
        with patch.object(provenance.subprocess, "check_output", return_value=value + "\n"):
            self.assertEqual(provenance.hardware(), value)
        with patch.object(provenance.subprocess, "check_output", return_value="\n"), \
                redirect_stderr(io.StringIO()) as stderr:
            self.assertIsNone(provenance.hardware())
        self.assertIn("no GPU information", stderr.getvalue())

    def test_source_identity_records_actual_revision(self):
        (self.root / ".git").mkdir()
        with patch.object(benchmark_provenance, "git", return_value="selected-revision"):
            identity = benchmark_provenance.upstream_identity(self.root, {"commit": "setup-pin", "url": "origin"})
        self.assertEqual(identity["commit"], "selected-revision")
        self.assertEqual(identity["path"], str(self.root))

    def test_source_archive_records_unknown_revision_instead_of_requiring_git(self):
        with patch.object(benchmark_provenance, "git") as git:
            identity = benchmark_provenance.upstream_identity(self.root, {"commit": "setup-pin"})
        self.assertIsNone(identity["commit"])
        git.assert_not_called()

    def test_instr_task_links_need_no_git_or_bridge_audit_but_must_target_selected_sources(self):
        paths = instr_runtime.source_paths(self.root)
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
        root = paths["robotwin_instr"]
        instr_runtime.install_bridge_files(root)
        links = instr_runtime._task_bridge.desired_links(root)
        for source, relative in links:
            target = paths["robotwin"] / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
        source, relative = links[0]
        target = paths["robotwin"] / relative
        with patch.object(instr_runtime, "_check_bridge") as audit:
            versions = instr_runtime.initialize_runtime(self.root)
            self.assertIsNone(versions["robotwin"]["commit"])
            self.assertEqual(versions["robotwin_instr"], dict(distribution="bundled", path=str(root),
                                                              commit=None, matches_bundle=True))
            source.write_text("# Task fixture with local changes\n")
            self.assertFalse(instr_runtime.initialize_runtime(self.root)["robotwin_instr"]["matches_bundle"])
            missing = root / "scripts/runtime_pins.json"
            missing.unlink()
            instr_runtime.install_bridge_files(root)
            self.assertTrue(missing.is_file())
            self.assertEqual(source.read_bytes(), (instr_runtime.TASK_SUITE_DIR / source.relative_to(root)).read_bytes())
            self.assertIsNone(instr_runtime.changed_bridge_file(root))
            audit.assert_not_called()
        self.assertFalse((self.root / ".robotwin-instr-bridge.lock").exists())
        for kind in ("foreign", "copy", "missing", "broken"):
            target.unlink(missing_ok=True)
            source.write_text("# Task fixture\n")
            if kind == "foreign":
                target.symlink_to(links[1][0])
            elif kind == "copy":
                target.write_text(source.read_text())
            elif kind == "broken":
                target.symlink_to(source)
                source.unlink()
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError, "Missing or foreign RoboTwin-Instr task bridge"):
                instr_runtime.initialize_runtime(self.root)

    def test_instr_setup_relinks_previous_tasks_and_preserves_checkout_and_assets(self):
        bridge = instr_runtime._task_bridge
        paths = instr_runtime.source_paths(self.root)
        old = self.root / "robotwin-instr"
        suite, simulator = paths["robotwin_instr"], paths["robotwin"]
        instr_runtime.install_bridge_files(old)
        instr_runtime.install_bridge_files(suite)
        old_checker = old / "tasks/envs/attribute_select.py"
        old_checker.write_text("# Previous installation with local changes\n")
        asset = simulator / "assets/example"
        asset.parent.mkdir(parents=True)
        asset.write_text("existing asset")
        links = bridge.desired_links(suite)
        records = []
        for source, rel in links:
            previous = source.relative_to(suite)
            target = simulator / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(old / previous)
            records.append(dict(source=str(previous), destination=str(rel), target=str(target.readlink())))
        state = simulator / bridge.STATE_NAME
        state.write_text(json.dumps(dict(schema_version=1, source_root=str(old),
                                         target_root=str(simulator), links=records)))
        with patch.object(bridge, "REPO_ROOT", suite), patch.object(bridge, "desired_links", return_value=links), \
                patch.object(bridge, "check_compatibility", return_value=("simulator-pin", False, False)), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            target = simulator / links[-1][1]
            previous = target.readlink()
            target.unlink()
            target.write_text("User file")
            with self.assertRaisesRegex(bridge.BridgeError, "collision|preflight"):
                bridge.bridge(simulator, previous_source=old)
            self.assertEqual((simulator / links[0][1]).readlink(), Path(records[0]["target"]))
            self.assertEqual(target.read_text(), "User file")
            target.unlink()
            target.symlink_to(previous)
            with patch.object(bridge, "_atomic_write_json", side_effect=OSError("cannot write state")), \
                    self.assertRaisesRegex(bridge.BridgeError, "rolled back"):
                bridge.bridge(simulator, previous_source=old)
            for record in records:
                self.assertEqual((simulator / record["destination"]).readlink(), Path(record["target"]))
            bridge.bridge(simulator, previous_source=old)
            bridge.bridge(simulator, check=True)
        self.assertTrue(all((simulator / rel).resolve() == source for source, rel in links))
        self.assertEqual(old_checker.read_text(), "# Previous installation with local changes\n")
        self.assertEqual(asset.read_text(), "existing asset")
        self.assertEqual(json.loads(state.read_text())["source_root"], str(suite))

    def test_instr_records_changed_configs_and_patches_without_a_baseline(self):
        with installed_runtime(self.root, instr_runtime):
            folder = instr_runtime.source_paths(self.root)["robotwin"] / "assets/embodiments"
            config = folder / "config.yml"
            (self.root / "installation.json").unlink()
            config.write_text("updated geometry\n")
            (self.root / "planner.py").write_text("updated planner\n")
            current = instr_runtime.validate_runtime(self.root)
            self.assertEqual(current["embodiment_configs"]["embodiments/config.yml"], provenance.sha256(config))
            self.assertEqual(current["patches"]["mplib/planner.py"]["sha256"], provenance.sha256(self.root / "planner.py"))
            config.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing generated embodiment configs"):
                instr_runtime.validate_runtime(self.root)

    def test_import_origin_and_required_assets_still_checked(self):
        for public in (xpl, instr_runtime):
            with self.subTest(benchmark=public.__name__), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with installed_runtime(root, public):
                    with patch.dict("sys.modules", curobo=SimpleNamespace(__file__="/other/curobo.py", __name__="curobo")):
                        with self.assertRaisesRegex(RuntimeError, "[Cc]u[Rr]obo"):
                            public.validate_runtime(root)
                    robotwin = root / "RoboTwin" if public is xpl else instr_runtime.source_paths(root)["robotwin"]
                    (robotwin / "assets/objects").rmdir()
                    with self.assertRaisesRegex(RuntimeError, "Missing official assets"):
                        public.validate_runtime(root)

    def test_xpl_does_not_require_installation_receipts(self):
        with installed_runtime(self.root, xpl):
            for name in ("installation.json", "assets.json", "official-patches.json"):
                (self.root / name).unlink()
            current = xpl.validate_runtime(self.root)
            self.assertIsNone(current["assets_receipt"])
            self.assertIsNone(current["patches_receipt"])

    def test_xpl_evaluator_keeps_runtime_identity_without_full_environment_export(self):
        from benchmarks.robotwin import evaluate
        with installed_runtime(self.root, xpl) as packages:
            packages["new-debugger"] = "2.0"
            expected = xpl.validate_runtime(self.root)
            args = SimpleNamespace(runtime=self.root, output=self.root / "out", server="fixture", mode="smoke",
                                   tasks=["task"], task_configs=["demo_clean"], episodes=1, seed_start=100000,
                                   max_seed_attempts=5000, execute_steps=20, sim_workers=1)
            with patch.object(evaluate, "parse_args", return_value=args), \
                    patch.object(evaluate, "ModelClient") as client, \
                    patch.object(evaluate, "runtime_metadata", return_value={}), \
                    patch.object(evaluate, "run_tasks"):
                client.return_value.__enter__.return_value.metadata = {}
                evaluate.main()
            manifest = json.loads((args.output / "manifest.json").read_text())
            self.assertEqual(manifest["installation"], expected)
            self.assertNotIn("packages", manifest["installation"])
            self.assertFalse((args.output / "environment.json").exists())

    def test_instr_startup_uses_readiness_without_repeating_source_initialization(self):
        from benchmarks.robotwin_instr import evaluate
        args = SimpleNamespace(runtime=self.root, output=self.root / "out",
                               tasks=["task"], blocks=1, block_keys=None, sim_workers=1,
                               server="fixture", mode="smoke", execute_steps=20)
        spec = dict(task="task", blocks=1, modes=["mode"], episodes=[dict(block=0, mode="mode")])
        with patch.object(evaluate, "parse_args", return_value=args), \
                patch.object(evaluate, "validate_runtime", return_value={"versions": {}}) as validate, \
                patch.object(instr_runtime, "initialize_runtime") as initialize, \
                patch.object(evaluate, "catalog", return_value=([spec], ["task"])), \
                patch.object(evaluate, "ModelClient") as client, \
                patch.object(evaluate, "runtime_metadata", return_value={}), \
                patch.object(evaluate, "block_results", return_value=(result for result in ())):
            client.return_value.__enter__.return_value.metadata = {}
            evaluate.main([])
            validate.assert_called_once_with(self.root)
            initialize.assert_not_called()
            client.assert_called_once()


if __name__ == "__main__":
    unittest.main()
