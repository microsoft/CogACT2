"""Check checkpoint identity and the external HTTP contract without loading a GPU model."""
import base64
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
import yaml

from benchmarks import serve as benchmark_server
from cogact.inference import serve as inference
from cogact.inference.client import ModelClient
from cogact.inference.provenance import sha256, source_manifest

SERVICE_CLASS = "cogact.inference.service.CogACTService"

# Fixture options are independent of any benchmark's production protocol.
MODEL_OPTIONS = {
    "dataset_class": "SyntheticSingleArmDataset",
    "cfg_scale": 1.5,
    "cfg_baseline": "visual_only",
    "has_left": False,
    "has_right": True,
    "use_bf16": False,
    "auto_cast_bf16": True,
    "num_ddim_steps": 10,
    "sampler_type": "uniform",
    "attn_backend": "sdpa",
}


def robotwin_config(experiment="synthetic-robotwin"):
    """A compatible metadata fixture, independent of any trained weight identity."""
    return {
        "task_name": experiment, "vla_prepend_rows": 21,
        "model": {"action_chunk_size": 51, "vl_encoders": [{"model_name_or_path": "pinned/backbone"}]},
        "train_dataset": {"datasets_params": {
            "common": {"action_space": "camera", "state_space": "camera",
                       "translation_action_from_state_type": "abs", "rotation_action_from_state_type": "abs",
                       "state_include_gripper": True},
            "RobotwinEpisodicDataset": {"unified_end_frame": True, "image_history": {"offsets": [-30]},
                                       "image_size": [352, 256], "instruction_prefix": ""},
        }},
    }


class NormalizationTest(unittest.TestCase):
    def test_shared_fov_statistics_load_without_separate_history_statistics(self):
        from cogact.inference.service import CogACTService

        service = CogACTService.__new__(CogACTService)
        service.dataset_class = "LiberoEpisodicDataset"
        service.extra_encoder_configs = {"fov": {}, "history_state": {}}
        config = {
            "unnorm_key": "robot", "norm_type": "q01_q99", "clip_value": 50.0,
            "use_action_norm": False, "use_state_norm": False,
            "statistics_dict": {"robot": {"fov": {"q01": [0., 0.], "q99": [2., 4.]}}},
        }
        with tempfile.TemporaryDirectory() as checkpoint:
            (Path(checkpoint) / "norm_config.json").write_text(json.dumps([config]))
            service.load_norm_config(checkpoint)
        self.assertEqual(set(service.norm_manager.norms), {"fov"})
        np.testing.assert_array_equal(service.norm_manager.unnormalize("fov", np.array([0.5, 0.5])), [1.5, 3.0])


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {
            "task_name": "selected-experiment",
            "model": {"vl_encoders": [{"model_name_or_path": "pinned/backbone"}]},
            "train_dataset": {"datasets_params": {
                "SyntheticSingleArmDataset": {},
            }},
        }
        for name in inference.CHECKPOINT_FILES:
            (self.root / name).write_text("{}")
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "meta.json").write_text('{"epoch": 9, "global_step": 10000}')
        expected = {
            "experiment": "selected-experiment",
            "meta": {"epoch": 9, "global_step": 10000},
            "sha256": {
                name: sha256(self.root / name)
                for name in inference.CHECKPOINT_FILES
            },
        }
        self.pin = expected

    def test_partial_checkpoint_is_rejected_by_the_shared_loader(self):
        from cogact.inference import service

        model = torch.nn.Linear(2, 1)
        (self.root / "config.yaml").write_text(yaml.safe_dump({"vla_name": "CogACT2", "model": {}}))
        torch.save({"weight": model.weight.detach()}, self.root / "weights.pt")
        with patch.object(service, "CogACT2", return_value=model):
            for strict in (False, True):
                with self.subTest(strict=strict), self.assertRaisesRegex(RuntimeError, 'Missing key.*"bias"'):
                    service.load(self.root, strict=strict)

    def test_records_selected_weights_without_requiring_a_reference_hash(self):
        (self.root / "weights_ema.pt").write_bytes(b"other model")
        checkpoint = inference.verify_checkpoint(self.root)
        self.assertEqual(checkpoint.hashes["weights_ema.pt"], sha256(self.root / "weights_ema.pt"))
        self.assertNotEqual(checkpoint.hashes, self.pin["sha256"])

    def test_records_another_training_step(self):
        (self.root / "meta.json").write_text('{"epoch": 9, "global_step": 20000}')
        self.assertEqual(inference.verify_checkpoint(self.root).metadata["global_step"], 20000)

    def test_accepts_checkpoint_without_training_metadata(self):
        (self.root / "meta.json").unlink()
        checkpoint = inference.verify_checkpoint(self.root)
        self.assertEqual(checkpoint.metadata, {})
        self.assertEqual(checkpoint.hashes, {
            name: sha256(self.root / name)
            for name in inference.CHECKPOINT_FILES if name != "meta.json"
        })

    def test_hub_id_and_model_url_verify_the_same_files_as_a_local_export(self):
        repo_id = "microsoft/CogACT2-LIBERO"
        local = inference.verify_checkpoint(self.root)
        url = "https://huggingface.co/" + repo_id
        for source in (repo_id, url, url + "/"):
            with self.subTest(source=source), patch(
                "huggingface_hub.snapshot_download", return_value=str(self.root)
            ) as download:
                self.assertEqual(inference.verify_checkpoint(source), local)
                download.assert_called_once_with(repo_id=repo_id, allow_patterns=list(inference.CHECKPOINT_FILES))

    def test_robodojo_hub_download_selects_standard_weights(self):
        from benchmarks.robodojo import protocol

        repo_id = "microsoft/CogACT2-RoboDojo"
        (self.root / "weights_ema.pt").rename(self.root / "weights.pt")
        with patch("huggingface_hub.snapshot_download", return_value=str(self.root)) as download:
            checkpoint = inference.verify_checkpoint(repo_id, use_ema=protocol.EXPECTED_MODEL_CONFIG["ema"])
        self.assertIn("weights.pt", checkpoint.hashes)
        self.assertIn("weights.pt", download.call_args.kwargs["allow_patterns"])
        self.assertNotIn("weights_ema.pt", download.call_args.kwargs["allow_patterns"])

    def test_repo_shaped_local_directory_and_explicit_missing_path_stay_local(self):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        directory = Path("owner/model")
        directory.mkdir(parents=True)
        for name in inference.CHECKPOINT_FILES:
            Path(name).rename(directory / name)
        with patch("huggingface_hub.snapshot_download") as download:
            self.assertEqual(inference.verify_checkpoint("owner/model").hashes, self.pin["sha256"])
            with self.assertRaises(FileNotFoundError):
                inference.verify_checkpoint("./missing/model")
            download.assert_not_called()

    def test_requires_a_model_repository_url(self):
        with patch("huggingface_hub.snapshot_download") as download:
            for url in ("https://example.org/owner/model", "https://huggingface.co/owner/model/blob/main/config.yaml"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "model URL"):
                    inference.verify_checkpoint(url)
            download.assert_not_called()

    def test_release_export_expands_fixed_options_without_rewriting_source(self):
        from benchmarks.libero_common import model_settings

        model = self.config["model"]
        model["act_head"] = {"position_embedding": {"pe_type": "hwt_rope"},
                             "flow_matching_config": {"net": {"model_type": "DiT-L"}}}
        model["state_encoder"] = {"state_mask_prob": 0.0}
        self.config["vla_name"] = "CogACT2"
        self.config["train_dataset"] = {"data_mix": "libero", "datasets_params": {
            "common": {}, "LiberoEpisodicDataset": {"image_history": {"offsets": [-30]}}}}
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config))
        checkpoint = inference.verify_checkpoint(self.root)
        model_settings.validate_checkpoint(checkpoint)
        effective = checkpoint.config["model"]
        self.assertIs(effective["use_cognition_token"], False)
        self.assertIs(effective["use_prenorm_feature"], False)
        self.assertEqual(effective["state_encoder"], {
            "state_mask_prob": 0.0, "use_state_in_llm": False, "use_state_in_act_head": True})
        self.assertEqual(effective["act_head"]["flow_matching_config"]["net"], {
            "model_type": "DiT-L", "time_injection": "adaln", "residual_init": "scaled"})
        self.assertEqual(checkpoint.hashes["config.yaml"], sha256(path))
        self.assertEqual(yaml.safe_load(path.read_text()), self.config)

        self.config["train_dataset"]["datasets_params"]["common"]["data_version"] = "new"
        path.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError, "observation/history contract"):
            model_settings.validate_checkpoint(inference.verify_checkpoint(self.root))

        model["use_prenorm_feature"] = True
        path.write_text(yaml.safe_dump(self.config))
        self.assertEqual(inference.verify_checkpoint(self.root).config, self.config)

    def test_robotwin_accepts_other_experiments_and_steps_but_rejects_wrong_action_contract(self):
        from benchmarks.robotwin import protocol
        from benchmarks.robotwin_instr import protocol as instr_protocol

        self.assertFalse(hasattr(protocol, "CHECKPOINT_PIN"))
        self.assertNotIn("checkpoint", protocol.EXPECTED_MODEL_CONFIG)
        self.assertNotIn("checkpoint", protocol.PINS)
        for step in (10000, 20000):
            (self.root / "config.yaml").write_text(yaml.safe_dump(robotwin_config(f"other-experiment-{step}")))
            (self.root / "meta.json").write_text('{"epoch": 1, "global_step": %d}' % step)
            (self.root / "weights_ema.pt").write_bytes(f"synthetic weights {step}".encode())
            checkpoint = inference.verify_checkpoint(self.root)
            for settings in (protocol, instr_protocol):
                settings.validate_checkpoint(checkpoint)
            self.assertEqual(checkpoint.metadata["global_step"], step)
            self.assertEqual(checkpoint.config["task_name"], f"other-experiment-{step}")
            self.assertEqual(checkpoint.hashes, {name: sha256(self.root / name) for name in inference.CHECKPOINT_FILES})
        checkpoint.config["train_dataset"]["datasets_params"]["common"]["action_space"] = "robot"
        with self.assertRaisesRegex(ValueError, "frame/state convention"):
            protocol.validate_checkpoint(checkpoint)

    def test_libero_accepts_another_checkpoint_and_records_its_identity(self):
        from benchmarks.libero_common import model_settings

        self.config["task_name"] = "another-libero-experiment"
        self.config["train_dataset"]["datasets_params"] = {
            model_settings.DATASET_CLASS: {"data_version": "old", "image_history": {"offsets": [-30]}},
        }
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "meta.json").write_text('{"epoch": 19, "global_step": 20000}')
        (self.root / "weights_ema.pt").write_bytes(b"another checkpoint")
        checkpoint = inference.verify_checkpoint(self.root)
        model_settings.validate_checkpoint(checkpoint)
        self.assertEqual(checkpoint.config["task_name"], "another-libero-experiment")
        self.assertEqual(checkpoint.metadata, {"epoch": 19, "global_step": 20000})
        self.assertEqual(checkpoint.hashes, {
            name: sha256(self.root / name) for name in inference.CHECKPOINT_FILES
        })
        self.assertNotEqual(checkpoint.hashes, self.pin["sha256"])
        checkpoint.config["train_dataset"]["datasets_params"][model_settings.DATASET_CLASS]["image_history"]["offsets"] = [-1]
        with self.assertRaisesRegex(ValueError, "observation/history contract"):
            model_settings.validate_checkpoint(checkpoint)

    def test_unpinned_checkpoint_still_requires_ema_files(self):
        (self.root / "weights_ema.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            inference.verify_checkpoint(self.root)

    def test_plain_cli_loads_standard_weights_and_local_backbone(self):
        dataset = "SyntheticSingleArmDataset"
        backbone = self.root / "encoder"
        backbone.mkdir()
        self.config["model"]["vl_encoders"][0]["model_name_or_path"] = "encoder"
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "weights_ema.pt").rename(self.root / "weights.pt")
        app = Mock(extensions={"model_batch_queue": None})

        def check_load(saved_model_path, **options):
            derived = Path(saved_model_path)
            self.assertEqual((derived / "weights.pt").resolve(), self.root / "weights.pt")
            config = yaml.safe_load((derived / "config.yaml").read_text())
            self.assertEqual(config["model"]["vl_encoders"][0]["model_name_or_path"], str(backbone))
            self.assertEqual(options, dict(dataset_class=dataset, unnorm_key="arm", use_ema=False,
                                           strict=True, has_left=False, has_right=True, attn_backend="sdpa",
                                           cfg_scale=1.25, cfg_baseline="visual_only", num_ddim_steps=4))
            return Mock(first_frame={})

        with patch(SERVICE_CLASS, side_effect=check_load) as load, \
             patch("huggingface_hub.snapshot_download") as download, \
             patch.object(inference, "model_metadata", return_value={}), \
             patch.object(inference, "runtime_metadata", return_value={}), \
             patch.object(inference, "create_app", return_value=app) as create, patch("builtins.print"):
            inference.main(["--checkpoint", str(self.root), "--weights", "standard", "--host", "0.0.0.0",
                            "--arms", "right", "--unnorm-key", "arm",
                            "--image-types", "IMAGE_HEAD", "IMAGE_RIGHT", "--num-ddim-steps", "4",
                            "--cfg-scale", "1.25", "--cfg-baseline", "visual_only"])
        load.assert_called_once()
        download.assert_not_called()
        self.assertEqual(create.call_args.args[1]["image_types"], ["IMAGE_HEAD", "IMAGE_RIGHT"])
        app.run.assert_called_once_with(host="0.0.0.0", port=5600, threaded=True, use_reloader=False)

    def test_plain_cli_requires_a_choice_for_multiple_dataset_configs(self):
        datasets = self.config["train_dataset"]["datasets_params"]
        datasets.update(common={}, OtherRobotDataset={})
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
        args = ["--checkpoint", str(self.root), "--image-types", "IMAGE_HEAD"]
        with patch.object(inference, "serve") as serve, patch("builtins.print"):
            for flags in ([], ["--dataset-class", "common"], ["--dataset-class", "Missing"]):
                with self.subTest(flags=flags), patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    with self.assertRaises(SystemExit):
                        inference.main(args + flags)
                    self.assertIn("OtherRobotDataset", stderr.getvalue())
                    self.assertIn("SyntheticSingleArmDataset", stderr.getvalue())
            serve.assert_not_called()
            inference.main(args + ["--dataset-class", "OtherRobotDataset"])
            self.assertEqual(serve.call_args.args[2]["dataset_class"], "OtherRobotDataset")

    def test_derived_config_is_removed_on_failure(self):
        with patch(SERVICE_CLASS, side_effect=RuntimeError("loading failed")) as service_factory, patch.object(
            inference, "resolve_backbone", return_value=Path("/snapshot")
        ):
            with self.assertRaisesRegex(RuntimeError, "loading failed"):
                with inference.load_model(inference.verify_checkpoint(self.root), {}, MODEL_OPTIONS):
                    self.fail("Model loading should have failed")
            derived = Path(service_factory.call_args.kwargs["saved_model_path"])
        self.assertFalse(derived.exists())

    def test_loader_preserves_checkpoint_and_inference_settings(self):
        for dataset, has_left, include_meta in (("SyntheticSingleArmDataset", False, True),
                                               ("SyntheticDualArmDataset", True, False)):
            with self.subTest(dataset=dataset, include_meta=include_meta):
                if not include_meta:
                    (self.root / "meta.json").unlink()
                self.config["train_dataset"]["datasets_params"] = {dataset: {}}
                (self.root / "config.yaml").write_text(yaml.safe_dump(self.config))
                checkpoint = inference.verify_checkpoint(self.root)
                options = dict(MODEL_OPTIONS, dataset_class=dataset, has_left=has_left)
                with patch(SERVICE_CLASS) as factory, \
                     patch.object(inference, "resolve_backbone", return_value=Path("/snapshot")):
                    with inference.load_model(checkpoint, {}, options) as service:
                        self.assertIs(service, factory.return_value)
                        actual = dict(factory.call_args.kwargs)
                        derived = Path(actual.pop("saved_model_path"))
                        self.assertEqual(actual, dict(options, use_ema=True, strict=True))
                        expected = copy.deepcopy(self.config)
                        expected["model"]["vl_encoders"][0]["model_name_or_path"] = "/snapshot"
                        self.assertEqual(yaml.safe_load((derived / "config.yaml").read_text()), expected)
                        self.assertEqual((derived / "meta.json").exists(), include_meta)
                        for name in checkpoint.hashes:
                            if name != "config.yaml":
                                self.assertEqual((derived / name).resolve(), (self.root / name).resolve())
                    self.assertFalse(derived.exists())
                # Loading must not rewrite the selected checkpoint, including its config.
                self.assertEqual({name: sha256(self.root / name) for name in checkpoint.hashes},
                                 checkpoint.hashes)

    def test_source_archive_does_not_require_git_metadata(self):
        directory = self.root / "archive/benchmarks/candidate"
        directory.mkdir(parents=True)
        self.assertEqual(source_manifest(directory), {"commit": None, "dirty": None})
        (directory.parents[1] / ".git").mkdir()
        with patch("cogact.inference.provenance.git", side_effect=FileNotFoundError):
            self.assertEqual(source_manifest(directory), {"commit": None, "dirty": None})

    def test_source_identity_records_commit_and_dirty_state(self):
        root = self.root / "workspace"
        for folder, name in [("benchmarks/candidate", "evaluate.py"),
                             ("benchmarks/family_common", "adapter.py"),
                             ("cogact/inference", "serve.py"),
                             ("cogact/models", "model.py")]:
            (root / folder).mkdir(parents=True)
            (root / folder / name).write_text("# fixture\n")
        benchmark_dir = root / "benchmarks/candidate"
        subprocess.run(["git", "init", "--quiet", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@localhost",
                        "-c", "core.hooksPath=/dev/null", "commit", "--quiet", "--no-gpg-sign", "-m", "fixture"], check=True)
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        self.assertEqual(source_manifest(benchmark_dir), {"commit": commit, "dirty": False})
        for path in (root / "cogact/inference/serve.py",
                     root / "cogact/models/model.py",
                     root / "benchmarks/family_common/adapter.py", root / "untracked.py"):
            original = path.read_text() if path.exists() else None
            path.write_text("# changed\n")
            self.assertEqual(source_manifest(benchmark_dir), {"commit": commit, "dirty": True})
            if original is None:
                path.unlink()
            else:
                path.write_text(original)
        self.assertEqual(source_manifest(benchmark_dir), {"commit": commit, "dirty": False})

    def test_server_uses_each_protocols_model_and_source_identity(self):
        for benchmark in ("libero", "libero_plus", "libero_pro", "robotwin", "robotwin_instr", "robodojo"):
            name = f"benchmarks.{benchmark}.protocol"
            protocol = importlib.import_module(name)
            settings = getattr(protocol, "model_settings", protocol)
            for values in (protocol.MODEL_OPTIONS, protocol.EXPECTED_MODEL_CONFIG):
                self.assertEqual(values["cfg_baseline"], protocol.CFG_BASELINE)
                self.assertEqual(values["cfg_scale"], protocol.CFG_SCALE)
            if benchmark.startswith("libero"):
                self.assertNotIn("cfg_scale", settings.MODEL_OPTIONS)
            # A different protocol value catches accidental use of shared defaults.
            options = dict(protocol.MODEL_OPTIONS, cfg_scale=1.25, cfg_baseline="all_masked")
            cli = []
            # Cover protocol selection, an enabled CLI override and disabling
            # a protocol preset; the original protocol dict must not be mutated.
            if benchmark == "libero_plus":
                options["inference_preset"] = "fp32_trim"
                cli = ["--inference-preset", "bf16_trim"]
            elif benchmark == "libero_pro":
                options["inference_preset"] = "bf16_trim"
                cli = ["--inference-preset", "none"]
            effective = dict(options)
            if cli:
                effective["inference_preset"] = cli[-1]
            if benchmark == "libero":
                cli.extend(["--fp32", "--trim-condition-padding"])
                effective.update(fp32=True, trim_condition_padding=True)
            first_frame = {"enable": True, "mode": "prepend", "t": "relative"} if benchmark == "robodojo" else {}
            checkpoint, app = Mock(config={"model": {"first_frame": first_frame}}), Mock()
            app.extensions = {"model_batch_queue": None}
            with self.subTest(benchmark=benchmark), \
                 patch.object(protocol, "MODEL_OPTIONS", options), \
                 patch.object(inference, "verify_checkpoint", return_value=checkpoint) as verify, \
                 patch.object(settings, "validate_checkpoint") as validate, \
                 patch.object(inference, "load_model") as load, \
                 patch.object(inference, "model_metadata", return_value={}) as model_metadata, \
                 patch.object(inference, "runtime_metadata", return_value={"source": "fixture"}) as metadata, \
                 patch.object(inference, "create_app", return_value=app) as create, \
                 patch("builtins.print"):
                service = load.return_value.__enter__.return_value
                service.first_frame = first_frame
                service._native_resize_short_edge = protocol.EXPECTED_MODEL_CONFIG.get("resize_short_edge")
                source = "https://huggingface.co/microsoft/CogACT2-LIBERO" if benchmark == "libero" else str(self.root)
                benchmark_server.main(["--protocol", name, "--checkpoint", source, "--port", "5678", *cli])
                self.assertEqual(protocol.DEFAULT_SIM_WORKERS, 1)
                verify.assert_called_once_with(source, use_ema=(benchmark != "robodojo"))
                validate.assert_called_once_with(checkpoint)
                load.assert_called_once_with(checkpoint, settings.BACKBONE_PIN, effective)
                model_metadata.assert_called_once_with(checkpoint, load.return_value.__enter__.return_value,
                                                       settings.BACKBONE_PIN, effective)
                self.assertEqual(protocol.MODEL_OPTIONS, options)
                self.assertEqual(metadata.call_count, 1)
                self.assertEqual(metadata.call_args.args[0], Path(protocol.__file__).resolve().parent)
                create.assert_called_once_with(load.return_value.__enter__.return_value, {
                    **(dict(first_frame=first_frame, requires_observation_frame_id=True, resize_short_edge=288)
                       if first_frame else {}),
                    "image_types": list(settings.IMAGE_TYPES),
                    "history_offset": settings.HISTORY_OFFSET,
                    "history_state": protocol.EXPECTED_MODEL_CONFIG["history_state"],
                    **inference.batching_metadata(), "source": "fixture",
                }, settings.IMAGE_TYPES)
                app.run.assert_called_once_with(host="127.0.0.1", port=5678, threaded=True, use_reloader=False)

    def test_batch_cli_overrides_protocol_and_shutdown_closes_queue(self):
        from benchmarks.libero import protocol
        for cli, size, wait in (([], 4, 50), (["--max-batch-size", "1"], 1, 0),
                                (["--max-batch-size", "2", "--batch-wait-ms", "0"], 2, 0)):
            options = {"max_batch_size": 4, "batch_wait_ms": 50}
            batcher, app = Mock(), Mock()
            app.extensions = {"model_batch_queue": batcher}
            app.run.side_effect = RuntimeError("server stopped")
            with self.subTest(cli=cli), patch.object(protocol, "SERVER_OPTIONS", options), \
                 patch.object(inference, "verify_checkpoint", return_value=Mock(config={})), \
                 patch.object(protocol.model_settings, "validate_checkpoint"), \
                 patch.object(inference, "load_model"), \
                 patch.object(inference, "model_metadata", return_value={}), \
                 patch.object(inference, "runtime_metadata", return_value={}), \
                 patch.object(inference, "create_app", return_value=app) as create, \
                 patch("builtins.print"):
                with self.assertRaisesRegex(RuntimeError, "server stopped"):
                    benchmark_server.main(["--protocol", protocol.__name__, "--checkpoint", str(self.root), *cli])
                manifest = create.call_args.args[1]
                self.assertEqual(manifest['batch_size'], 1 if size == 1 else None)
                self.assertEqual(manifest['batching'], inference.batching_metadata(size, wait)['batching'])
                self.assertEqual(options, {"max_batch_size": 4, "batch_wait_ms": 50})
                batcher.close.assert_called_once()

        with patch.object(inference, "verify_checkpoint") as verify:
            with self.assertRaises(ValueError):
                benchmark_server.main(["--protocol", protocol.__name__, "--checkpoint", str(self.root),
                                       "--max-batch-size", "0"])
            verify.assert_not_called()


class ModelClientTest(unittest.TestCase):
    def test_request_preserves_payload_and_closes_connection(self):
        session = Mock()
        metadata = {"checkpoint": {"weights_ema.pt": "selected"}, "batch_size": 1}
        session.get.return_value.json.return_value = metadata
        session.post.return_value.json.return_value = {"action": "fixture"}
        payload = {"seed": 1234, "instruction": "Keep This Text", "history_state": {}}
        with patch.dict("sys.modules", requests=Mock(Session=Mock(return_value=session))):
            with ModelClient("http://unused/", metadata) as client:
                self.assertEqual(client.metadata, metadata)
                self.assertEqual(client.predict(payload), {"action": "fixture"})
        session.get.assert_called_once_with("http://unused/config", timeout=30)
        session.post.assert_called_once_with("http://unused/infer", json=payload, timeout=600)
        session.post.return_value.raise_for_status.assert_called_once()
        session.close.assert_called_once()

    def test_validation_and_request_errors_close_without_retry(self):
        for failure in ("handshake", "checkpoint", "request", "rollout"):
            session = Mock()
            session.get.return_value.json.return_value = {"checkpoint": "selected"}
            if failure == "handshake":
                session.get.return_value.raise_for_status.side_effect = RuntimeError("handshake")
            elif failure == "checkpoint":
                session.get.return_value.json.return_value["checkpoint"] = "wrong"
            elif failure == "request":
                session.post.return_value.raise_for_status.side_effect = RuntimeError("request")
            with self.subTest(failure=failure), \
                    patch.dict("sys.modules", requests=Mock(Session=Mock(return_value=session))), \
                    self.assertRaises((ValueError, RuntimeError)):
                with ModelClient("http://unused", {"checkpoint": "selected"}) as client:
                    if failure == "rollout":
                        raise RuntimeError("simulator failure")
                    client.predict({"seed": 42})
            self.assertEqual(session.post.call_count, int(failure == "request"))
            session.close.assert_called_once()


class ModelService:
    def step(self, **inputs):
        self.inputs = inputs
        self.inference_mode = torch.is_inference_mode_enabled()
        return [{
            "action_type_info": {"needs_step_by_step": False},
            "action": {
                "ROBOT_RIGHT_TRANS": [[0.1, 0.2, 0.3]] * 16,
                "ROBOT_RIGHT_ROT_MAT": np.tile(np.eye(3), (16, 1, 1)).tolist(),
                "ROBOT_RIGHT_GRIPPER": [[1.0]] * 16,
            },
        }]


class HttpContractTest(unittest.TestCase):
    def setUp(self):
        stream = io.BytesIO()
        Image.new("RGB", (4, 4), (10, 20, 30)).save(stream, format="PNG")
        self.payload = {
            "images": [base64.b64encode(stream.getvalue()).decode()] * 4,
            "image_types": [
                "IMAGE_HISTORY_HEAD", "IMAGE_HISTORY_RIGHT", "IMAGE_HEAD", "IMAGE_RIGHT",
            ],
            "instruction": "KITCHEN SCENE3 moved",
            "state": {"ROBOT_RIGHT_TRANS": [1, 2, 3]},
            "history_state": {"ROBOT_RIGHT_TRANS": [4, 5, 6]},
            "intrinsics": [np.eye(3).tolist()] * 4,
            "seed": 42000100002,
            "cfg_scale": 7.0,
            "cfg_baseline": "all_masked",
        }
        self.service = ModelService()
        self.manifest = {"robot_chunk": 16, "cfg_scale": 1.5, "cfg_baseline": "visual_only"}
        self.app = inference.create_app(self.service, self.manifest, tuple(self.payload["image_types"]))
        self.app.testing = True
        self.client = self.app.test_client()

    def test_preserves_request_fields_and_fixed_model_settings(self):
        self.assertEqual(self.client.get("/config").get_json(), self.manifest)
        response = self.client.post("/infer", json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["action"]["ROBOT_RIGHT_TRANS"]), 16)
        actual = self.service.inputs
        self.assertEqual(actual["task_description"], ["KITCHEN SCENE3 moved"])
        self.assertEqual(actual["inference_seeds"], [42000100002])
        self.assertEqual(actual["cfg_scale"], 1.5)
        self.assertEqual(actual["cfg_baseline"], "visual_only")
        self.assertTrue(self.service.inference_mode)
        self.assertTrue(actual["return_dict"])
        self.assertFalse(actual["verbose"])
        self.assertEqual([x.name for x in actual["image_types"][0]], self.payload["image_types"])
        np.testing.assert_array_equal(actual["state"][0]["ROBOT_RIGHT_TRANS"], [1, 2, 3])
        np.testing.assert_array_equal(actual["history_state"][0]["ROBOT_RIGHT_TRANS"], [4, 5, 6])
        self.assertEqual(actual["state"][0]["ROBOT_RIGHT_TRANS"].dtype, np.float32)
        self.assertEqual(actual["intrinsics_per_view"][0][0].dtype, np.float32)
        for image in actual["image_list"][0]:
            self.assertEqual(image.getpixel((0, 0)), (10, 20, 30))

    def test_rejects_invalid_views_and_seeds_before_inference(self):
        changes = [("images", self.payload["images"][:-1]),
                   ("image_types", list(reversed(self.payload["image_types"])))]
        changes += [("seed", seed) for seed in (None, True, 1.5, "7", -1, 2**63)]
        with patch.object(self.service, "step") as step:
            for field, value in changes:
                with self.subTest(field=field, value=value):
                    self.assertEqual(self.client.post("/infer", json=dict(self.payload, **{field: value})).status_code, 400)
            step.assert_not_called()

    def test_history_state_list_preserves_offset_order(self):
        history = [{"ROBOT_RIGHT_TRANS": [float(i), 0, 0]} for i in (2, 1)]
        response = self.client.post("/infer", json=dict(self.payload, history_state=history))
        self.assertEqual(response.status_code, 200)
        states, = self.service.inputs["history_state"]
        self.assertEqual([state["ROBOT_RIGHT_TRANS"].tolist() for state in states], [[2, 0, 0], [1, 0, 0]])

    def test_three_views_dual_arm_actions_and_optional_camera_inputs(self):
        image_types = ["IMAGE_HEAD", "IMAGE_LEFT", "IMAGE_RIGHT"]
        payload = dict(self.payload)
        payload["images"] = payload["images"][:3]
        payload["image_types"] = image_types
        payload["state"] = {"ROBOT_LEFT_TRANS": [1, 2, 3], "ROBOT_RIGHT_TRANS": [4, 5, 6]}
        payload.pop("history_state")
        payload.pop("intrinsics")
        payload["extrinsics"] = [np.eye(4).tolist()] * 3
        result = {"action": {"ROBOT_LEFT_TRANS": [[1, 2, 3]] * 8, "ROBOT_RIGHT_TRANS": [[4, 5, 6]] * 8}}
        app = inference.create_app(self.service, self.manifest, image_types)
        app.testing = True
        with patch.object(self.service, "step", return_value=[result]) as step:
            response = app.test_client().post("/infer", json=payload)
        self.assertEqual(response.get_json(), result)
        actual = step.call_args.kwargs
        self.assertEqual(len(actual["image_list"][0]), 3)
        self.assertNotIn("history_state", actual)
        self.assertNotIn("intrinsics_per_view", actual)
        self.assertEqual(np.asarray(actual["extrinsics_per_view"]).shape, (1, 3, 4, 4))
        np.testing.assert_array_equal(actual["state"][0]["ROBOT_LEFT_TRANS"], [1, 2, 3])

    def test_concurrent_clients_use_single_sample_inference_without_overlap(self):
        barrier = threading.Barrier(4)
        activity_lock = threading.Lock()
        calls = []
        active, peak = 0, 0

        def step(**inputs):
            nonlocal active, peak
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(len(inputs["image_list"]), 1)
            self.assertEqual(len(inputs["inference_seeds"]), 1)
            with activity_lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)  # Give other HTTP threads a chance to enter.
                calls.append(inputs)
                return [{"seed": inputs["inference_seeds"][0],
                         "instruction": inputs["task_description"][0],
                         "state": inputs["state"][0]["ROBOT_RIGHT_TRANS"].tolist()}]
            finally:
                with activity_lock:
                    active -= 1

        def request_one(index):
            payload = copy.deepcopy(self.payload)
            payload.update(seed=index, instruction="task " + str(index), state={"ROBOT_RIGHT_TRANS": [index, 2, 3]})
            barrier.wait(timeout=5)
            with self.app.test_client() as client:
                return client.post("/infer", json=payload).get_json()

        with patch.object(self.service, "step", side_effect=step):
            with ThreadPoolExecutor(4) as clients:
                results = list(clients.map(request_one, [3, 0, 2, 1]))
        self.assertEqual(peak, 1)
        self.assertEqual(len(calls), 4)
        for index, result in zip([3, 0, 2, 1], results):
            self.assertEqual(result, {"seed": index, "instruction": "task " + str(index), "state": [index, 2, 3]})
        self.assertTrue(all(call["cfg_scale"] == 1.5 for call in calls))

    def test_model_errors_release_the_lock_and_reject_wrong_result_counts(self):
        expected = {"ok": True}
        with patch.object(self.service, "step", side_effect=[RuntimeError("fixture failure"), [], [{}, {}], [expected]]):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                self.client.post("/infer", json=self.payload)
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "exactly one"):
                    self.client.post("/infer", json=self.payload)
            self.assertEqual(self.client.post("/infer", json=self.payload).get_json(), expected)

    def test_batch_http_preserves_each_request_and_runs_in_one_model_thread(self):
        manifest = dict(self.manifest, **inference.batching_metadata(4, 1000))
        app = inference.create_app(self.service, manifest, self.payload["image_types"])
        app.testing = True
        self.addCleanup(app.extensions["model_batch_queue"].close)
        barrier = threading.Barrier(4)

        def step(**inputs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(len(inputs["image_list"]), 4)
            self.assertEqual(inputs["cfg_scale"], 1.5)
            return [{"seed": seed, "instruction": text, "state": state["ROBOT_RIGHT_TRANS"].tolist()}
                    for seed, text, state in zip(inputs["inference_seeds"], inputs["task_description"], inputs["state"])]

        def request_one(seed):
            payload = dict(self.payload, seed=seed, instruction=str(seed), state={"ROBOT_RIGHT_TRANS": [seed, 2, 3]})
            barrier.wait(timeout=5)
            with app.test_client() as client:
                return client.post("/infer", json=payload).get_json()

        with patch.object(self.service, "step", side_effect=step) as call:
            with ThreadPoolExecutor(4) as clients:
                results = list(clients.map(request_one, [3, 0, 2, 1]))
        self.assertEqual(call.call_count, 1)
        for seed, result in zip([3, 0, 2, 1], results):
            self.assertEqual(result, {"seed": seed, "instruction": str(seed), "state": [seed, 2, 3]})
        self.assertEqual(app.test_client().get("/config").get_json(), manifest)


if __name__ == "__main__":
    unittest.main()
