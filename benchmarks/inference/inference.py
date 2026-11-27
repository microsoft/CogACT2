"""Serve a CogACT checkpoint over HTTP with an explicit robot and camera layout."""
import argparse
import base64
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.inference import INFERENCE_PRESETS
from benchmarks.inference.provenance import runtime_metadata, sha256
from benchmarks.inference.batching import BatchQueue, batching_metadata

CHECKPOINT_FILES = (
    "weights_ema.pt", "config.yaml", "meta.json",
    "norm_config.json", "action_feature.json",
)


@dataclass
class VerifiedCheckpoint:
    directory: Path
    config: dict
    metadata: dict
    hashes: dict


def _checkpoint_directory(source, files):
    """Resolve a local directory or a Hugging Face model repository to disk."""
    directory = Path(source).expanduser()
    if not isinstance(source, str) or directory.exists():
        return directory

    if "://" in source:
        url = urlsplit(source)
        repo_id = url.path.strip("/")
        if (url.scheme, url.netloc) != ("https", "huggingface.co") or repo_id.count("/") != 1:
            raise ValueError("Expected a Hugging Face model URL such as https://huggingface.co/owner/model")
    elif re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*/?", source):
        repo_id = source.rstrip("/")
    else:
        return directory

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo_id, allow_patterns=list(files)))


def _apply_release_config_defaults(config):
    """Expand the fixed v4.5 export settings used by the bundled benchmark model."""
    if not isinstance(config, dict) or config.get("vla_name") != "CogACT2" or "trainer" in config:
        return
    dataset = config.get("train_dataset", {})
    if dataset.get("data_mix") not in ("libero", "robotwin"):
        return
    model = config["model"]
    head = model["act_head"]
    if head["position_embedding"]["pe_type"] != "hwt_rope":
        return
    sections = [
        (model, {"use_cognition_token": False, "use_prenorm_feature": False}),
        (model["state_encoder"], {"use_state_in_llm": False, "use_state_in_act_head": True}),
        (head["flow_matching_config"]["net"], {"time_injection": "adaln", "residual_init": "scaled"}),
    ]
    if dataset["data_mix"] == "libero":
        params = dataset["datasets_params"]
        sections.append((params["LiberoEpisodicDataset"], {"data_version": params["common"].get("data_version", "old")}))
    # Release exports omit this entire group. Explicit benchmark configurations
    # use the bundled model's own defaults for any settings they leave out.
    if any(not defaults.keys().isdisjoint(section) for section, defaults in sections):
        return
    for section, defaults in sections:
        section.update(defaults)


def verify_checkpoint(directory, *, use_ema=True):
    """Resolve a checkpoint, read optional training metadata and hash its files."""
    import yaml

    weights = "weights_ema.pt" if use_ema else "weights.pt"
    files = (weights, *CHECKPOINT_FILES[1:])
    directory = _checkpoint_directory(directory, files)
    paths = [directory / name for name in files]
    paths = [path for path in paths if path.name != "meta.json" or path.exists()]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    config = yaml.safe_load((directory / "config.yaml").read_text())
    _apply_release_config_defaults(config)
    meta_path = directory / "meta.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    print("Computing checkpoint SHA256s...", flush=True)
    hashes = {path.name: sha256(path) for path in paths}
    return VerifiedCheckpoint(directory, config, metadata, hashes)


def resolve_backbone(config, pin, *, checkpoint_dir=None):
    from huggingface_hub import snapshot_download

    if config["model"]["vl_encoders"][0]["model_name_or_path"] != pin["repo"]:
        raise ValueError("Unexpected pretrained backbone in checkpoint")
    if checkpoint_dir is not None:
        local = checkpoint_dir / Path(pin["repo"]).expanduser()
        if local.is_dir():
            if pin["revision"] is not None:
                raise ValueError("A backbone revision applies only to a Hugging Face model ID")
            return local.resolve()
    return Path(snapshot_download(
        pin["repo"], revision=pin["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    ))


@contextmanager
def load_model(checkpoint, backbone_pin, options):
    """Strictly load the verified weights with the selected CogACTService options."""
    import yaml
    from benchmarks.inference.cogact.inference.model_inference_batch import CogACTService

    backbone_path = resolve_backbone(checkpoint.config, backbone_pin, checkpoint_dir=checkpoint.directory)
    # Keep the derived directory alive until the service stops; clean it on errors.
    with tempfile.TemporaryDirectory(prefix="cogact-eval-load-") as loading_directory:
        loading_directory = Path(loading_directory)
        for name in checkpoint.hashes:
            if name != "config.yaml":
                (loading_directory / name).symlink_to((checkpoint.directory / name).resolve())
        config = copy.deepcopy(checkpoint.config)
        config["model"]["vl_encoders"][0]["model_name_or_path"] = str(backbone_path)
        (loading_directory / "config.yaml").write_text(yaml.safe_dump(config))
        yield CogACTService(
            saved_model_path=str(loading_directory), use_ema="weights_ema.pt" in checkpoint.hashes,
            strict=True, **options
        )


def model_metadata(checkpoint, service, backbone_pin, options):
    """Describe the loaded model and the inputs its checkpoint expects."""
    import torch
    from benchmarks.inference.cogact.utils.image_history import history_offsets

    config = checkpoint.config
    dataset = service.configs["train_dataset"]["datasets_params"]["common"]
    return {
        "checkpoint": checkpoint.hashes,
        "meta": checkpoint.metadata,
        "task_name": config.get("task_name"),
        # Auxiliary prediction rows are removed by CogACTService before return.
        "robot_chunk": config["model"]["action_chunk_size"] - config.get("vla_prepend_rows", 0),
        "image_size": service.image_size,
        "ema": "weights_ema.pt" in checkpoint.hashes,
        "dataset_class": service.dataset_class,
        "has_left": service.has_left,
        "has_right": service.has_right,
        "history_state": "history_state" in service.extra_encoder_configs,
        "history_offsets": history_offsets(dataset.get("image_history", {})),
        "strict_load": True,
        "cfg_scale": service.cfg_scale,
        "cfg_baseline": service.cfg_baseline,
        "attention": getattr(service.vla.act_head.net, "attn_backend", options["attn_backend"]),
        "weights_dtype": "bfloat16" if service.use_bf16 else "float32",
        "autocast": "bfloat16" if service.auto_cast_bf16 else None,
        "inference_preset": service.inference_preset,
        "trim_condition_padding": getattr(service.vla.act_head, "trim_condition_padding", False),
        "dense_fusion": "none",
        "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32,
                 "cudnn": torch.backends.cudnn.allow_tf32},
        "num_ddim_steps": service.num_ddim_steps,
        "sampler": service.sampler_type,
        "backbone": backbone_pin,
    }


def encode_image(array):
    """Transport exact pixels; camera orientation and resizing belong to the adapter."""
    from PIL import Image

    stream = io.BytesIO()
    # Low PNG compression trades larger payloads for less CPU encoding work,
    # while preserving every decoded pixel.
    Image.fromarray(array).save(stream, format="PNG", compress_level=1)
    return base64.b64encode(stream.getvalue()).decode("ascii")


class ModelClient:
    """Own one verified HTTP connection; policies own seeds, history and actions.

    Use as a context manager so failed requests and rollouts also close the
    connection. Requests are never retried or reseeded by this transport layer.
    """

    def __init__(self, server, expected):
        import requests

        self.server = server.rstrip("/")
        self.session = requests.Session()
        try:
            response = self.session.get(self.server + "/config", timeout=30)
            response.raise_for_status()
            self.metadata = response.json()
            for key, value in expected.items():
                if self.metadata.get(key) != value:
                    raise ValueError("Unexpected model config: %s=%r" % (key, self.metadata.get(key)))
        except BaseException:
            self.session.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.session.close()

    def reset_session(self, session_id):
        response = self.session.post(self.server + "/reset", json={"session_ids": [session_id]}, timeout=30)
        response.raise_for_status()

    def predict(self, payload):
        response = self.session.post(self.server + "/infer", json=payload, timeout=600)
        response.raise_for_status()
        return response.json()


def decode_request(payload, image_types):
    """Decode one model input; the caller supplies the exact camera/history order."""
    import numpy as np
    from PIL import Image
    from benchmarks.inference.cogact.models.vl_encoder.feature_types import FeatureType

    if type(payload["seed"]) is not int or not 0 <= payload["seed"] < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if len(payload["images"]) != len(image_types) or payload["image_types"] != list(image_types):
        raise ValueError("Unexpected image count or view order")
    images = [
        Image.open(io.BytesIO(base64.b64decode(value, validate=True))).convert("RGB")
        for value in payload["images"]
    ]

    def decode_state(state):
        return {key: np.asarray(value, dtype=np.float32) for key, value in state.items()}

    inputs = {
        "image_list": [images],
        "image_types": [[FeatureType[name] for name in image_types]],
        "task_description": [payload["instruction"]],
        "state": [decode_state(payload["state"])],
        # Seeded requests remain independent of requests from other clients.
        "inference_seeds": [payload["seed"]],
    }
    if "history_state" in payload:
        history = payload["history_state"]
        states = [decode_state(state) for state in history] if isinstance(history, list) else decode_state(history)
        inputs["history_state"] = [states]
    for field in ("intrinsics", "extrinsics"):
        if field in payload:
            inputs[field + "_per_view"] = [[
                np.asarray(matrix, dtype=np.float32) for matrix in payload[field]
            ]]
    return inputs


def create_app(service, manifest, image_types, *, queue_factory=BatchQueue):
    from flask import Flask, jsonify, request
    import torch

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    model_lock = threading.Lock()

    first_frame = manifest.get("requires_session_id", False)

    def predict(inputs):
        if first_frame:
            inputs = dict(inputs, _first_frame_prepared=True)
        # inference_mode is thread-local; enter it in the thread running the model.
        with torch.inference_mode():
            return service.step(
                **inputs, cfg_scale=manifest["cfg_scale"], cfg_baseline=manifest["cfg_baseline"],
                return_dict=True, verbose=False,
            )

    settings = manifest.get("batching", batching_metadata()["batching"])
    batcher = (queue_factory(predict, settings["max_batch_size"], settings["batch_wait_ms"])
               if settings["max_batch_size"] > 1 else None)
    app.extensions["model_batch_queue"] = batcher

    @app.get("/config")
    def get_config():
        return jsonify(manifest)

    if first_frame:
        @app.post("/reset")
        def reset():
            ids = request.get_json().get("session_ids")
            if not isinstance(ids, list) or not ids:
                return jsonify(error="Provide episode session_ids"), 400
            try:
                for key in ids:
                    service.first_frame_memory.validate_session_id(key)
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            service.reset(ids)
            return jsonify(status="reset")

    @app.post("/infer")
    def infer():
        payload = request.get_json()
        if manifest.get("history_state") and "history_state" not in payload:
            raise ValueError("Model requires history_state")
        inputs = decode_request(payload, image_types)
        if first_frame:
            try:
                prepared = service.prepare_first_frame_batch(
                    inputs["image_list"], inputs["image_types"], [payload.get("session_id")],
                    inputs.get("intrinsics_per_view"), inputs.get("extrinsics_per_view"),
                    observation_frame_ids=[payload.get("observation_frame_id")])
            except (TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 400
            inputs.update({key: value for key, value in prepared.items() if value is not None})
        if batcher is not None:
            return jsonify(batcher.submit(inputs).result(timeout=600))
        # Multiple sims may decode requests concurrently; only one uses the model.
        with model_lock:
            results = predict(inputs)
        if not isinstance(results, list) or len(results) != 1:
            raise RuntimeError("Model must return exactly one result per request")
        result = results[0]
        # Arm layout and action shapes are validated by the benchmark policy.
        return jsonify(result)

    return app


@contextmanager
def open_model(checkpoint, backbone_pin, options):
    with load_model(checkpoint, backbone_pin, options) as service:
        yield service, model_metadata(checkpoint, service, backbone_pin, options)


def server_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", required=True,
                        help="Local checkpoint directory, Hugging Face model ID (owner/model), or model URL")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--fp32", action="store_true", default=None,
                        help="Use full FP32 inference with autocast and TF32 disabled")
    parser.add_argument("--trim-condition-padding", action="store_true", default=None,
                        help="Remove the common masked condition suffix before action sampling")
    parser.add_argument("--inference-preset", choices=INFERENCE_PRESETS)
    parser.add_argument("--max-batch-size", type=int, help="Maximum requests per model call")
    parser.add_argument("--batch-wait-ms", type=float, help="Maximum batch collection wait in milliseconds")
    return parser


def serving_options(args, model_options, server_options=None):
    """Apply explicit CLI overrides without modifying the caller's defaults."""
    model = dict(model_options)
    batching = dict(server_options or {})
    for name in ("fp32", "trim_condition_padding", "inference_preset"):
        if getattr(args, name) is not None:
            model[name] = getattr(args, name)
    for name in ("max_batch_size", "batch_wait_ms"):
        if getattr(args, name) is not None:
            batching[name] = getattr(args, name)
    return model, batching_metadata(**batching)


def serve(checkpoint, backbone, options, *, image_types, port, metadata, source_dir):
    with open_model(checkpoint, backbone, options) as (service, model_info):
        manifest = {
            **model_info,
            "image_types": list(image_types),
            **metadata,
            **runtime_metadata(source_dir, "numpy", "scipy", "Pillow", "torchvision",
                               "transformers", "tokenizers", "timm", "triton"),
        }
        memory = getattr(service, "first_frame", {})
        if memory.get("enable") is True:
            manifest.update(first_frame=memory, requires_session_id=True,
                            requires_observation_frame_id=memory["t"] == "relative",
                            resize_short_edge=service._native_resize_short_edge)
        app = create_app(service, manifest, image_types)
        print(json.dumps(manifest, indent=2), flush=True)
        try:
            app.run(host="127.0.0.1", port=port, threaded=True, use_reloader=False)
        finally:
            batcher = app.extensions["model_batch_queue"]
            if batcher is not None:
                batcher.close()


def main(argv=None):
    parser = server_parser(__doc__)
    parser.add_argument("--dataset-class", help="Select a dataset configuration when the checkpoint has several")
    parser.add_argument("--image-types", nargs="+", required=True, metavar="VIEW",
                        help="Ordered camera roles in each request, including history views")
    parser.add_argument("--arms", choices=("left", "right", "both"), default="both")
    parser.add_argument("--weights", choices=("ema", "standard"), default="ema")
    parser.add_argument("--unnorm-key", help="Select a normalization block when the checkpoint has several")
    parser.add_argument("--attn-backend", choices=("sdpa", "fa2", "fa4", "auto", "eager"), default="sdpa")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--cfg-baseline", choices=("visual_only", "all_masked", "none"), default="all_masked")
    parser.add_argument("--num-ddim-steps", type=int, default=10, help="Number of action sampling steps")
    args = parser.parse_args(argv)

    from benchmarks.inference.cogact.models.vl_encoder.feature_types import FeatureType, IMAGE_FEATURE_TYPES

    input_roles = {role.name for role in IMAGE_FEATURE_TYPES if role != FeatureType.IMAGE_INITIAL_HEAD}
    if not all(role in input_roles for role in args.image_types):
        parser.error("--image-types must use camera roles from: " + ", ".join(sorted(input_roles)))
    if args.num_ddim_steps < 1:
        parser.error("--num-ddim-steps must be positive")
    options, batching = serving_options(args, {
        "unnorm_key": args.unnorm_key,
        "has_left": args.arms in ("left", "both"), "has_right": args.arms in ("right", "both"),
        "attn_backend": args.attn_backend, "cfg_scale": args.cfg_scale,
        "cfg_baseline": args.cfg_baseline, "num_ddim_steps": args.num_ddim_steps,
    })
    checkpoint = verify_checkpoint(args.checkpoint, use_ema=args.weights == "ema")
    datasets = [name for name in checkpoint.config["train_dataset"]["datasets_params"] if name != "common"]
    if not datasets:
        parser.error("The checkpoint has no dataset entry in train_dataset.datasets_params")
    dataset_class = args.dataset_class
    if dataset_class is None and len(datasets) == 1:
        dataset_class = datasets[0]
    if dataset_class not in datasets:
        parser.error("Select one of the checkpoint's configurations with --dataset-class: " + ", ".join(datasets))
    options["dataset_class"] = dataset_class
    backbone = {"repo": checkpoint.config["model"]["vl_encoders"][0]["model_name_or_path"], "revision": None}
    serve(checkpoint, backbone, options, image_types=args.image_types, port=args.port,
          metadata=batching, source_dir=Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
