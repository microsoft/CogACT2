# CogACT2 inference API

`cogact-infer` serves one checkpoint on `127.0.0.1:5600` by default. Each HTTP request supplies one observation and returns one action chunk. To install the server and send a recorded observation, follow the [README quick start](../README.md#inference).

Clients migrating from `cogact.inference.serve_batch` can send their image files
as base64 strings in the JSON `images` array at `POST /infer`. Rename
`task_description` to `instruction` and supply an integer `seed` for every
request. Select `--weights standard` to keep using `weights.pt`.

## Server configuration

For a local checkpoint trained on both arms and three current camera views, start the server with the matching view order.

```bash
CUDA_VISIBLE_DEVICES=0 cogact-infer \
  --checkpoint /path/to/checkpoint \
  --arms both --image-types IMAGE_HEAD IMAGE_LEFT IMAGE_RIGHT
```

`--checkpoint` also accepts a Hugging Face model ID or model page URL. The server loads the backbone named in `config.yaml`. A local checkpoint directory contains the following files.

| File | Purpose |
| --- | --- |
| `config.yaml` | Model architecture, backbone, image preprocessing, robot conventions and history settings. Set the VL encoder name to `Qwen35VLEncoder` for Qwen3.5 and Qwen3-VL backbones. The encoder takes image and text tokens and returns post-norm final-layer features. |
| `weights_ema.pt` or `weights.pt` | The server loads EMA weights by default. Pass `--weights standard` to load `weights.pt`. Only the selected file is required. |
| `norm_config.json` | Input and output statistics use CogACT's Gaussian (`gaussian`) or quantile-bound modes (such as `q01_q99` and its alias `original`). Use `--unnorm-key NAME` to select a block when the file contains several. |
| `action_feature.json` | Layout of the action and state features exported with the model. |
| `meta.json` | Optional training metadata returned by `GET /config`. |

The action head uses HWT RoPE, a current-state token and shared adaLN timestep conditioning. Each DiT block runs once. RoboDojo checkpoints also condition the action head on the episode's first head-camera frame. Checkpoint loading uses CogACT's loss registry, which supports `SimpleLossCalculator` for all three released models.

The server supports the `fov` and `history_state` extra encoders. FOV comes from the current cameras' intrinsics. Historical states use the checkpoint's state normalization. The server requires the selected weights to match the model's parameter names and shapes.

| Option | When to use it |
| --- | --- |
| `--arms`, `--image-types` | Select `left`, `right` or `both` (default). List every input view in the checkpoint's expected order, including historical views. The client repeats this order in each request. |
| `--dataset-class NAME` | Select a robot configuration when `train_dataset.datasets_params` contains multiple entries besides `common`. With a single entry the server selects it automatically. The selected entry supplies image preprocessing and state conventions, including gripper fields. |
| `--host`, `--port` | Listen on `127.0.0.1:5600` by default. To accept connections from another machine, bind to the server's network address or use `--host 0.0.0.0`. |
| `--cfg-scale`, `--cfg-baseline` | Set the classifier-free guidance scale (default `1.0`) and baseline (`all_masked`, `visual_only` or `none`). Use the settings for your checkpoint. |
| `--num-ddim-steps` | Set the number of sampling steps per prediction (default `10`). The checkpoint determines the number of robot actions returned. |
| `--max-batch-size`, `--batch-wait-ms` | The server processes one request at a time by default. A larger batch size lets it combine concurrent requests, waiting up to 20 ms by default to collect them. Each client still sends one observation. |
| `--backend`, `--duort-mode`, `--duort-max-seq-len` | Select `default` (eager PyTorch) or `duort` (optional CUDA-Graph execution with `--max-batch-size 1` and SDPA). `--duort-mode sync` (default) runs fresh VLM + DiT per request; `async` refreshes VLM features in background slices (exposing `POST /reset` for explicit episode boundaries). |

Run `cogact-infer --help` for precision, attention backend and inference preset options. For optional kernels, see [Acceleration](../README.md#acceleration).

## GET /config

```bash
curl -fsS http://127.0.0.1:5600/config
```

Use these response fields to prepare observations and interpret predictions.

| Field | Meaning |
| --- | --- |
| `dataset_class`, `has_left`, `has_right` | Selected robot configuration and active arms. |
| `image_types`, `image_size` | Ordered input view names and the model's configured resize dimensions (width, height). Some checkpoints use native dimensions or a short-edge resize. |
| `history_offsets`, `history_state` | Frame selectors in input order and whether the client must also supply state for those frames. Negative offsets are relative to the current frame. Nonnegative indices count from the start of the episode. |
| `robot_chunk` | Number of robot action steps in one response, after removing auxiliary prediction rows. |
| `requires_observation_frame_id` | When true, each request must include the current control-frame index for relative first-frame timing. |
| `checkpoint`, `meta`, `ema` | Hashes of the loaded checkpoint files, optional training metadata and whether the server loaded EMA weights. |

The response also records the backbone, effective sampling settings, precision, batching and runtime versions.

## POST /infer

Send a JSON object with `Content-Type: application/json`. Each field describes one observation, without an outer batch dimension. The maximum request body size is 32 MiB, including the base64 text.

```bash
curl -fsS http://127.0.0.1:5600/infer \
  -H 'Content-Type: application/json' --data-binary @observation.json
```

### Request fields

| Field | Format | Meaning |
| --- | --- | --- |
| `instruction` | String, required | Task instruction for this observation. |
| `seed` | Integer, required | Sampling seed for this prediction, from `0` through `2**63 - 1`. |
| `images` | List of strings, required | One base64-encoded image per view. The supplied clients encode RGB images as PNG. |
| `image_types` | List of strings, required | Copy the exact names and order from `GET /config`. Each name identifies the image at the same index, including historical views. |
| `state` | Object, required | Current robot measurements in the feature layout described below. |
| `history_state` | List of objects, conditional | Required when `/config` reports `history_state: true`. Supply one object in the same format as `state` per entry in `history_offsets`, in order. A single offset also accepts one object directly. |
| `intrinsics` | List of 3 × 3 matrices, checkpoint-dependent | Normalized camera intrinsics per view. Divide the first row of the pixel intrinsic matrix by image width and the second row by image height. |
| `extrinsics` | List of 3 × 4 or 4 × 4 matrices, checkpoint-dependent | World-to-camera transforms per view. For both calibration fields, align each matrix with the image at the same index, including its capture time. |
| `observation_frame_id` | Integer, conditional | Required when `requires_observation_frame_id` is true. Count control frames from 0 at the episode start. |

For example, the released LIBERO checkpoint uses two historical views (head, right wrist) followed by the two current views in the same order. It uses the state from 30 control steps earlier. During the first 30 steps the adapter uses the first observation for history. The recorded request includes the four images, matching intrinsics, current state and historical state. [Sample observation](../benchmarks/libero/sample_observation.json.gz)

For the released RoboDojo checkpoint, start `cogact-infer` with `--weights standard`.
Use the following view order for both `--image-types` and the request. Keep the
head image and calibration from frame 0 on the client and include them as
`IMAGE_INITIAL_HEAD` on every prediction.
At control frame `n`, the history image comes from frame `max(0, n - 25)`,
the three current views come from frame `n`, and `observation_frame_id` is `n`.
Each request can be replayed independently.

```text
IMAGE_HISTORY_HEAD IMAGE_HEAD IMAGE_LEFT IMAGE_RIGHT IMAGE_INITIAL_HEAD
```

### Robot state

Use the keys for each active arm and the representation expected by the checkpoint. The examples below use the right arm. Left-arm keys use the `ROBOT_LEFT_` prefix.

| Key | Shape | Meaning |
| --- | --- | --- |
| `ROBOT_RIGHT_TRANS` | `[3]` | Current end-effector position in the robot's world frame, in metres. |
| `ROBOT_RIGHT_ROT_MAT` | `[3, 3]` | Current end-effector orientation in that frame, as a rotation matrix. |
| `ROBOT_RIGHT_GRIPPER` | `[1]` | Current gripper value when the checkpoint uses per-arm gripper state. LIBERO uses `FRANKA_GRIPPER` with two finger positions, shape `[2]`. |
| `ROBOT_RIGHT_JOINTS_6DOF` or `ROBOT_RIGHT_JOINTS` | `[6]` or `[7]` | Joint positions for checkpoints that use joint state. The configured joint count selects the key. |

### Action response

The top-level JSON object contains `action` and `action_type_info`. In `action`, the first array dimension is time. For an end-effector checkpoint with an active right arm, the main fields are as follows, with `T = robot_chunk` from `/config`.

| Key inside `action` | Shape | Meaning |
| --- | --- | --- |
| `ROBOT_RIGHT_TRANS` | `[T, 3]` | End-effector position targets in metres. |
| `ROBOT_RIGHT_ROT_MAT` | `[T, 3, 3]` | One end-effector rotation matrix per step. |
| `ROBOT_RIGHT_GRIPPER` | `[T, 1]` | One gripper command per step, in the checkpoint's convention. |

Left-arm targets follow the same naming scheme. Joint-space checkpoints return joint targets for the enabled arms. The released LIBERO example returns 16 absolute right-arm targets in world coordinates.

| Key inside `action_type_info` | Meaning |
| --- | --- |
| `translation_type`, `rotation_type` | The checkpoint's primary translation and rotation representations before the service decodes the targets. |
| `action_space` | The checkpoint's primary action space, such as `robot`, `camera` or `joint`. |
| `camera_to_robot_converted` | True when the service has already transformed camera-space predictions back to the robot frame. |
| `needs_step_by_step` | True when the client must accumulate successive relative predictions to obtain absolute targets. |
