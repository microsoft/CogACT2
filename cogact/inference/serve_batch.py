"""
serve_batch.py

A batched deployment server for CogACT. Collects concurrent HTTP requests
into a batch and runs them through the model in a single GPU forward pass.

Usage:
    python -m cogact.inference.serve_batch \
        --saved_model_path <your_model_path> \
        --unnorm_key fractal20220817_data \
        --cfg_scale 1.5 \
        --port 5500 \
        --max_batch_size 8

The server exposes inference, reset, health, and config endpoints.
"""

import numpy as np
from PIL import Image
import os
import argparse
import json
import time
import threading
import queue
from concurrent.futures import Future
from uuid import uuid4

import yaml
from flask import Flask, request, jsonify

app = Flask(__name__)

from cogact.inference.model_inference_batch import CogACTService
from cogact.inference.serve_batch_test import _run_dummy_inference

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--saved_model_path", "--checkpoint_path",
                    dest="saved_model_path", type=str, default="")
parser.add_argument("--unnorm_key", type=str, default=None)
parser.add_argument("--image_size", type=str, nargs="+", default=["224", "224"],
                    help="Image size: W, W H, or per-view 'W1,H1;W2,H2'. "
                         "Use '0 0' to skip resize.")
parser.add_argument("--cfg_scale", type=float, default=1.0)
parser.add_argument("--num_ddim_steps", type=int, default=10)
parser.add_argument("--port", type=int, default=5500)
parser.add_argument("--use_bf16", action="store_true", default=True)
parser.add_argument("--auto_cast_bf16", action="store_true")
parser.add_argument("--action_chunking", action="store_true", default=True)
parser.add_argument("--use_state", "--use-state", dest="use_state",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="Use robot state for every inference request")
parser.add_argument("--has_left", "--has-left", dest="has_left",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="Enable left-arm action output")
parser.add_argument("--has_right", "--has-right", dest="has_right",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="Enable right-arm action output")
parser.add_argument("--log_folder", "--log_dir",
                    dest="log_folder", type=str, default=None)
parser.add_argument("--convert_rotation_to_matrix", action="store_true", default=True,
                    help="Convert Euler/quaternion/6D rotations to rotation matrices")
parser.add_argument("--return_delta", action="store_true", default=False,
                    help="Return delta actions instead of converting them to absolute actions")
parser.add_argument("--dataset_class", type=str, default="LiberoEpisodicDataset",
                    help="The dataset class name used for loading instruction_prefix from config")
# Flow-matching sampler selection (mutually exclusive families)
parser.add_argument("--sampler_type", type=str, default="uniform",
                    choices=["uniform", "rescale", "polynomial", "two_stage"],
                    help="Flow-matching time-schedule sampler: 'uniform', 'rescale' "
                         "(uses --rescale_t), 'polynomial' (uses --polynomial_power), "
                         "or 'two_stage' (fixed coarse-to-fine 19-step schedule, "
                         "ignores --num_ddim_steps)")
parser.add_argument("--rescale_t", type=float, default=1.0,
                    help="Mobius rescale factor for sampler_type='rescale'. Must stay 1.0 for the other samplers.")
parser.add_argument("--polynomial_power", type=float, default=None,
                    help="Power p in t_i = (1-i/N)**p for sampler_type='polynomial'. Required when polynomial is selected.")
# Batching parameters
parser.add_argument("--max_batch_size", type=int, default=8,
                    help="Maximum number of requests to batch together")
parser.add_argument("--write_log", "--log_requests",
                    dest="write_log", action="store_true",
                    help="Log request/response structure to disk without raw inputs or action values")
# Startup sanity check
parser.add_argument("--num_tests", type=int, default=3,
                    help="Number of dummy inference runs before starting Flask. "
                         "0 to skip. Used to surface ckpt/config errors early.")
parser.add_argument("--num_images", type=int, default=None,
                    help="Number of dummy images per test. None = auto-detect from ckpt config view_number.")
parser.add_argument("--use_ema", action="store_true", default=False,
                    help="Load EMA weights (weights_ema.pt) instead of weights.pt.")

def parse_image_size(values):
    """Parse CLI resize values into None or a list of PIL (W, H) tuples."""
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    if len(values) == 1 and ";" in values[0]:
        parts = values[0].split(";")
    elif len(values) == 1 and "," in values[0]:
        parts = [values[0]]
    elif len(values) in (1, 2):
        parts = [",".join(values)] if len(values) == 2 else [f"{values[0]},{values[0]}"]
    else:
        raise ValueError("image_size accepts W, W H, W,H, or W1,H1;W2,H2")
    try:
        sizes = [tuple(int(v.strip()) for v in part.split(",")) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid image_size: {values}") from exc
    if any(len(size) != 2 for size in sizes):
        raise ValueError(f"each image_size entry must contain W,H: {values}")
    if any(w < 0 or h < 0 or (w == 0) != (h == 0) for w, h in sizes):
        raise ValueError(f"image_size dimensions must be positive, or both zero: {values}")
    if all(size == (0, 0) for size in sizes):
        return None
    if any(size == (0, 0) for size in sizes):
        raise ValueError("image_size cannot mix disabled and enabled views")
    return sizes


def summarize_log_payload(value):
    """Return structural metadata without retaining request or response values."""
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Image.Image):
        return {"type": "image", "size": list(value.size), "mode": value.mode}
    if isinstance(value, dict):
        return {str(key): summarize_log_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        summary = {"type": type(value).__name__, "length": len(value)}
        if value:
            summary["item_type"] = type(value[0]).__name__
        return summary
    return {"type": type(value).__name__}


args = parser.parse_args()
try:
    args.image_size = parse_image_size(args.image_size)
except ValueError as exc:
    parser.error(str(exc))
if args.max_batch_size <= 0:
    parser.error("--max_batch_size must be positive")
if args.num_tests < 0:
    parser.error("--num_tests must be non-negative")
if args.num_images is not None and args.num_images <= 0:
    parser.error("--num_images must be positive")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
inferencer = CogACTService(
    saved_model_path=args.saved_model_path,
    unnorm_key=args.unnorm_key,
    image_size=args.image_size,
    cfg_scale=args.cfg_scale,
    num_ddim_steps=args.num_ddim_steps,
    use_bf16=args.use_bf16,
    auto_cast_bf16=args.auto_cast_bf16,
    action_chunking=args.action_chunking,
    use_state=args.use_state,
    has_left=args.has_left,
    has_right=args.has_right,
    convert_delta_to_absolute=not args.return_delta,
    convert_rotation_to_matrix=args.convert_rotation_to_matrix,
    dataset_class=args.dataset_class,
    sampler_type=args.sampler_type,
    rescale_t=args.rescale_t,
    polynomial_power=args.polynomial_power,
    use_ema=args.use_ema,
    args=args,
)


# ---------------------------------------------------------------------------
# Startup dummy inference: surface ckpt/config errors before Flask starts.
# ---------------------------------------------------------------------------
def _detect_view_number(ckpt_path: str) -> int:
    """Read view_number from ckpt config.yaml; fall back to 1."""
    cfg_pth = os.path.join(ckpt_path, "config.yaml")
    if not os.path.exists(cfg_pth):
        print(f"[serve_batch] WARNING: no config.yaml at {cfg_pth}; defaulting num_images=1")
        return 1
    with open(cfg_pth) as f:
        cfg = yaml.safe_load(f) or {}
    ds = cfg.get("train_dataset", {}).get("datasets_params", {})
    for key in (args.dataset_class, "common"):
        n = ds.get(key, {}).get("view_number")
        if n is not None:
            return int(n)
    print(f"[serve_batch] WARNING: no view_number under "
          f"train_dataset.datasets_params.{{{args.dataset_class},common}}; defaulting num_images=1")
    return 1


if args.num_images is None:
    args.num_images = _detect_view_number(args.saved_model_path)
print(f"[serve_batch] view_number={args.num_images}")

if args.num_tests > 0:
    _run_dummy_inference(
        inferencer, image_sizes=args.image_size, num_images=args.num_images,
        num_tests=args.num_tests, has_left=args.has_left, has_right=args.has_right,
    )


# ---------------------------------------------------------------------------
# Request queue and worker thread
# ---------------------------------------------------------------------------
_request_queue: queue.Queue = queue.Queue()

_SIGNATURE_DEFAULTS = {
    "return_dict": False,
    "cfg_scale": args.cfg_scale,
    "num_ddim_steps": args.num_ddim_steps,
    "sampler_type": args.sampler_type,
    "rescale_t": args.rescale_t,
    "polynomial_power": args.polynomial_power,
    "return_all_steps_list": None,
}


def _freeze_signature_value(value):
    if isinstance(value, list):
        return tuple(_freeze_signature_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_signature_value(v)) for k, v in value.items()))
    return value


def _batch_signature(request_dict):
    """Return model-behavior scalars that must be uniform within a batch."""
    scalar_signature = tuple(
        (key, _freeze_signature_value(request_dict.get(key, default)))
        for key, default in _SIGNATURE_DEFAULTS.items()
    )
    camera_presence = tuple(
        (key, request_dict.get(key) is not None)
        for key in ("image_types", "intrinsics_per_view", "extrinsics_per_view")
    )
    return scalar_signature + camera_presence


def _partition_compatible(first, candidates, max_batch_size):
    """Select a compatible batch while preserving incompatible request order."""
    batch = [first]
    pending = []
    signature = _batch_signature(first[0])
    for item in candidates:
        if len(batch) < max_batch_size and _batch_signature(item[0]) == signature:
            batch.append(item)
        else:
            pending.append(item)
    return batch, pending


def _inference_worker():
    """
    Background thread that collects requests from the queue and runs
    batched inference.  This is the *only* thread that touches the GPU.
    """
    pending: list[tuple[dict, Future]] = []
    while True:
        first = pending.pop(0) if pending else _request_queue.get(block=True)
        batch, pending = _partition_compatible(first, pending, args.max_batch_size)
        signature = _batch_signature(first[0])
        queued = []
        while True:
            try:
                queued.append(_request_queue.get_nowait())
            except queue.Empty:
                break
        if queued:
            queued_batch, pending_additions = _partition_compatible(
                first, queued, args.max_batch_size - len(batch) + 1
            )
            batch.extend(queued_batch[1:])
            pending.extend(pending_additions)

        # Run batched inference
        from datetime import datetime
        print(f"[BatchWorker] {datetime.now().strftime('%H:%M:%S.%f')} "
              f"Processing batch of {len(batch)} requests (signature={signature})")

        try:
            request_dicts = [b[0] for b in batch]
            shared_kwargs = {
                key: request_dicts[0].get(key, default)
                for key, default in _SIGNATURE_DEFAULTS.items()
            }
            results = inferencer.step(
                image_list=[r["image_list"] for r in request_dicts],
                image_types=[r.get("image_types") for r in request_dicts] if "image_types" in request_dicts[0] else None,
                task_description=[r.get("task_description") for r in request_dicts],
                state=[r.get("state") for r in request_dicts],
                intrinsics_per_view=[r.get("intrinsics_per_view") for r in request_dicts]
                    if "intrinsics_per_view" in request_dicts[0] else None,
                extrinsics_per_view=[r.get("extrinsics_per_view") for r in request_dicts]
                    if "extrinsics_per_view" in request_dicts[0] else None,
                verbose=False,
                **shared_kwargs,
            )
            if not isinstance(results, list) or len(results) != len(batch):
                raise RuntimeError(
                    f"batch inference returned {type(results).__name__} with length "
                    f"{len(results) if isinstance(results, list) else 'n/a'}; expected {len(batch)}"
                )
            return_dict = shared_kwargs["return_dict"]
            for result in results:
                if not isinstance(result, dict):
                    raise TypeError(f"batch result must be dict, got {type(result).__name__}")
                if return_dict and not {"action", "action_type_info"}.issubset(result):
                    raise ValueError("return_dict result must contain action and action_type_info")
            for i, (_, future) in enumerate(batch):
                future.set_result(results[i])
        except Exception as e:
            print(f"[BatchWorker] inference failed: {type(e).__name__}", flush=True)
            for _, future in batch:
                if not future.done():
                    future.set_exception(e)


_worker_thread = threading.Thread(target=_inference_worker, daemon=True)
_worker_thread.start()

# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------
import io


@app.route('/api/inference', methods=['POST'])
def inference():
    # ---- Parse images (identical to serve.py) ----
    image_list = []
    for key in request.files:
        if key.startswith("image_"):
            index = int(key[6:])
            image_file = request.files[key]
            try:
                image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
                image.load()
                image_list.append((index, image))
            except Exception as e:
                error_id = uuid4().hex
                app.logger.warning(
                    "Failed to load image_%s (error_id=%s, error_type=%s)",
                    index,
                    error_id,
                    type(e).__name__,
                )
                return jsonify({'error': f'Failed to load image_{index}', 'error_id': error_id}), 400
    image_list.sort(key=lambda x: x[0])
    image_list = [img[1] for img in image_list]

    # ---- Image count validation (PIL images only; numpy depth slots don't count) ----
    n_pil = sum(1 for x in image_list if isinstance(x, Image.Image))
    if args.num_images is not None:
        expected = args.num_images
        if n_pil != expected:
            return jsonify({'error': 'image count mismatch',
                            'expected': expected, 'received': n_pil}), 400

    # ---- Parse JSON query (identical to serve.py) ----
    query_file = request.files.get('json')
    if not query_file:
        return jsonify({'error': 'Missing json file'}), 400
    try:
        input_query = json.load(query_file)
    except Exception as e:
        error_id = uuid4().hex
        app.logger.warning(
            "Failed to parse request JSON (error_id=%s, error_type=%s)",
            error_id,
            type(e).__name__,
        )
        return jsonify({'error': 'Failed to parse json', 'error_id': error_id}), 400

    removed_camera_fields = {
        "head_intrinsic", "head_extrinsic", "gripper_intrinsic", "gripper_extrinsic"
    }
    unsupported = sorted(removed_camera_fields.intersection(input_query))
    if unsupported:
        return jsonify({
            'error': 'unsupported camera fields',
            'details': f"Use image_types/intrinsics_per_view/extrinsics_per_view; got {unsupported}",
        }), 400

    startup_only_fields = sorted({"use_state", "has_left", "has_right"}.intersection(input_query))
    if startup_only_fields:
        return jsonify({
            'error': 'startup-only fields in request',
            'details': f"Configure {startup_only_fields} when starting serve_batch.py",
        }), 400

    write_log = args.write_log

    # ---- Logging ----
    if write_log:
        if args.log_folder is not None:
            log_folder = args.log_folder
        else:
            # Derive log folder from saved_model_path
            model_path = args.saved_model_path
            ckpt_name = os.path.basename(model_path)
            parent_dir = os.path.dirname(model_path)
            exp_name = os.path.basename(os.path.dirname(parent_dir))
            log_folder = os.path.join("api_logs", exp_name, ckpt_name)
        os.makedirs(log_folder, exist_ok=True)
        name = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        query_log = {
            "model": os.path.basename(os.path.normpath(args.saved_model_path)),
            "image_count": len(image_list),
            "request": summarize_log_payload(input_query),
        }
        with open(os.path.join(log_folder, f"{name}_query.json"), "w") as f:
            json.dump(query_log, f, indent=4)

    # ---- State preprocessing (identical to serve.py) ----
    if "state" in input_query:
        if isinstance(input_query["state"], list):
            input_query["state"] = np.array(input_query["state"], dtype=np.float32)
        elif isinstance(input_query["state"], np.ndarray):
            pass
        elif isinstance(input_query["state"], dict):
            state_dict = input_query["state"]
            for key in state_dict:
                if isinstance(state_dict[key], list):
                    state_dict[key] = np.array(state_dict[key], dtype=np.float32)
        else:
            raise ValueError("state should be a list")

    # Per-view intrinsics/extrinsics for multi-view + PRoPE checkpoints.
    # Wire format: list[N_views] of 3x3 K / 4x4 (or 3x4) world2cam matrices.
    if "intrinsics_per_view" in input_query and input_query["intrinsics_per_view"] is not None:
        input_query["intrinsics_per_view"] = [
            np.array(k, dtype=np.float32) for k in input_query["intrinsics_per_view"]
        ]
    if "extrinsics_per_view" in input_query and input_query["extrinsics_per_view"] is not None:
        input_query["extrinsics_per_view"] = [
            np.array(e, dtype=np.float32) for e in input_query["extrinsics_per_view"]
        ]

    # image_types crosses the wire as strings (e.g. "image_head"); convert to
    # FeatureType members so the in-process pipeline (datasets / encoders /
    # type embedding) only ever deals with the IntEnum. Names match the enum
    # case-insensitively.
    if "image_types" in input_query and input_query["image_types"] is not None:
        from cogact.models.vl_encoder.feature_types import FeatureType
        input_query["image_types"] = [
            FeatureType[s.upper()] if isinstance(s, str) else FeatureType(int(s))
            for s in input_query["image_types"]
        ]

    for key in ("cfg_scale", "rescale_t", "polynomial_power"):
        if key in input_query and input_query[key] is not None:
            input_query[key] = float(input_query[key])
    if "num_ddim_steps" in input_query and input_query["num_ddim_steps"] is not None:
        input_query["num_ddim_steps"] = int(input_query["num_ddim_steps"])
    for key in ("return_dict",):
        if key in input_query and not isinstance(input_query[key], bool):
            return jsonify({'error': f"{key} must be a boolean"}), 400

    # ---- Enqueue and wait ----
    request_kwargs = dict(image_list=image_list, **input_query)
    future: Future = Future()
    _request_queue.put((request_kwargs, future))

    from datetime import datetime
    print(f"[Inference] {datetime.now().strftime('%H:%M:%S.%f')} Request enqueued, waiting for batch...")

    try:
        answer = future.result(timeout=300)
    except Exception as e:
        error_id = uuid4().hex
        app.logger.error(
            "Inference failed (error_id=%s, error_type=%s)",
            error_id,
            type(e).__name__,
        )
        return jsonify({
            'error': 'Inference failed',
            'error_id': error_id,
        }), 500

    # ---- Log answer ----
    if write_log:
        answer_log = {
            "model": os.path.basename(os.path.normpath(args.saved_model_path)),
            "response": summarize_log_payload(answer),
        }
        with open(os.path.join(log_folder, f"{name}_answer.json"), "w") as f:
            json.dump(answer_log, f, indent=4)

    return jsonify(answer)


@app.route('/api/reset', methods=['POST'])
def reset():
    inferencer.reset()
    return jsonify({"status": "reset"})


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "model": "CogACT"})


@app.route('/api/config', methods=['GET'])
def api_config():
    """Expose the number of camera views expected by the server."""
    return jsonify({"view_number": args.num_images})


if __name__ == "__main__":
    print(f"\n[serve_batch] Starting server on port {args.port} "
          f"(max_batch_size={args.max_batch_size})")
    app.run(host="0.0.0.0", debug=False, port=args.port)
