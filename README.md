# ManifoldVLA

ManifoldVLA is a research vision-language-action framework for generalizable
robotic manipulation. This repository contains the training and batch-inference
stack used with LIBERO, legacy RoboTwin, and unified processed-v2 robot data.
The default configuration uses Qwen3-VL, flow matching, and the historical
`cogact` Python package name.

> [!IMPORTANT]
> ManifoldVLA is research software. It is not a production service or a
> safety-certified robot-control system. Use it only in controlled environments
> with appropriate physical safeguards and qualified supervision.

## Release status

This repository is being prepared for public release. Model weights, the model
card, paper, and citation information will be linked here when available.
Training datasets are not distributed with this repository.

See [TRANSPARENCY.md](TRANSPARENCY.md) for the draft model transparency note,
including intended uses, limitations, risks, and mitigations.

## Installation

Python 3.10 or newer and a CUDA-compatible PyTorch installation are required.

```bash
pip install -e .
```

Flash Attention is optional. The default `attn_backend=auto` falls back to
PyTorch SDPA when Flash Attention is unavailable.

## Base models

The released configurations and planned ManifoldVLA checkpoints use
Qwen3-VL through the `Qwen35VLEncoder`, with this base model:

```text
Qwen/Qwen3-VL-2B-Instruct
```

The encoder also includes experimental support for dense Qwen3.5 models.
Qwen3.5 is not the base model for the planned released checkpoints.

Base models are downloaded separately and remain subject to their own license,
acceptable-use terms, and model-card limitations. They are not redistributed in
this source repository.

## Dataset statistics

Generate normalization statistics before training if the dataset does not
already contain them:

```bash
python scripts/dataset_statistics/get_dataset_statistics.py \
  --dataset-type libero \
  --dataset-folder /path/to/libero \
  --action-chunk-size 30
```

Use `--dataset-type robotwin --robotwin-data-format unified` for RoboTwin. Run
the command with `--help` to see action-representation options.

## Training

The baseline configuration is `configs/cogact_v4.yaml`. Required
machine-specific values are supplied as Hydra overrides:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_yaml.sh "$PWD/configs" cogact_v4.yaml \
  data_mount_dir=/path/to/datasets \
  output_root=/path/to/outputs \
  task_name=libero_finetune
```

Training writes local JSONL metrics by default. Weights & Biases is an optional
third-party service used only when a user explicitly selects, configures, and
authenticates it:

```bash
wandb login
CUDA_VISIBLE_DEVICES=0 bash scripts/run_yaml.sh "$PWD/configs" cogact_v4.yaml \
  data_mount_dir=/path/to/datasets \
  output_root=/path/to/outputs \
  task_name=libero_finetune \
  trainer.logger=[wandb] \
  wandb_project=manifoldvla \
  wandb_entity=YOUR_WANDB_ENTITY
```

Local filesystem paths and credential-like configuration values are redacted
before hyperparameters are sent to W&B. ManifoldVLA does not include Microsoft
telemetry.

For RoboTwin, add:

```text
train_dataset.data_mix=robotwin
```

Unified-v2 mixtures are generated from
`cogact/datasets/sub_datasets/unified_v2/specs.py`. For example:

```text
train_dataset.data_mix=unified_v2__RoboTwin2.0__aloha-agilex
```

Set `train_dataset.datasets_params.UnifiedV2EpisodicDataset.norm_statistics_file`
to the matching statistics JSON. The dataset root must contain the leaf paths
declared in `specs.py`.

`data_mount_dir` is the parent directory of the mixture's dataset folder. Use a
comma-separated `CUDA_VISIBLE_DEVICES` value for multi-GPU training. Checkpoints
are written below `output_root/task_name/checkpoints/` and include the resolved
configuration, normalization metadata, and action-feature layout.

### Fine-tuning a cotrain checkpoint

`configs/cogact_v4_cotrain_finetune.yaml` inherits the baseline and matches the
51-row Qwen3-VL-2B / DiT-L / `hwt_rope+raype` checkpoint architecture,
including 64 cognition tokens:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_yaml.sh "$PWD/configs" cogact_v4_cotrain_finetune.yaml \
  data_mount_dir=/path/to/datasets \
  output_root=/path/to/outputs \
  task_name=cotrain_robot_finetune \
  wandb_project=manifoldvla \
  wandb_entity=YOUR_WANDB_ENTITY \
  pretrain_model_load_path=/path/to/checkpoint/weights_ema.pt
```

Select the robot dataset and its matching statistics/action representation with
the overrides above. This is an architecture preset, not an automatic copy of
the pretraining dataset's normalization. RayPE requires valid per-view
`image_types`, `intrinsic_normalized`, and `cam2world` values during training.

The sequence-length configuration is consumed as follows:

| YAML key | Training use |
| --- | --- |
| `action_chunk_size: 51` | Total model sequence length, via `model.action_chunk_size` |
| `robot_action_chunk_size: 30` | Frame and episodic dataset target length |
| `vla_prepend_rows: 21` | Forwarded to `train_dataset.collator.vla_prepend_rows` |
| `train_dataset.collator.class: PaddedCollatorForCotrainV2` | Prepends zero labels and `False` masks to robot samples |
| `pretrain_model_load_strict: true` | Requires exact checkpoint keys and shapes |

Training batches contain `[B, 51, D]` labels and masks. Flow matching zeros the
noisy inputs at masked positions. The masked robot losses supervise only the
trailing 30 rows without diluting their denominator. The 21 prefix rows remain
in the model sequence to preserve pretrained action positions and are removed
only when robot inference returns the action chunk.

The training entry point rejects inconsistent model, collator, and dataset
lengths. Keep `random_chunk.enabled=false` with a prefix because the existing
random-chunk sampler is not prefix-aware. This preset supports robot-only
fine-tuning of the cotrain model; it does not add auxiliary vision datasets or
vision-task losses.

## Batch inference server

```bash
python -m cogact.inference.serve_batch \
  --saved_model_path /path/to/checkpoint \
  --dataset_class LiberoEpisodicDataset \
  --port 5500
```

Use `--dataset_class RobotwinEpisodicDataset` for RoboTwin. If a checkpoint
contains multiple normalization blocks, pass the exact block with
`--unnorm_key`. The server provides inference, health, reset, and config
endpoints and accepts concurrent requests as GPU batches.

Request logging is disabled by default. If `--write_log` is explicitly enabled,
the server records only field types, array shapes, and image dimensions. It
does not save images, instructions, robot state values, or predicted actions.

For robot/vision cotrain checkpoints, the server honors `vla_prepend_rows`: it
masks auxiliary rows during sampling and removes them before returning the
robot action chunk. A 51-row checkpoint with `vla_prepend_rows: 21` therefore
returns 30 robot actions.

Use `--use_ema` to load `weights_ema.pt` from the checkpoint directory. For
calibrated inference, send `image_types`, `intrinsics_per_view` (normalized by
image width and height), and `extrinsics_per_view` (world-to-camera matrices)
in the multipart JSON, alongside `task_description` and `state`.

## Testing

Run the CPU regression tests with:

```bash
python -m unittest discover -s tests -v
```

## Responsible use

Users must perform an independent risk assessment before operating physical
hardware. At minimum:

- use physical barriers, workspace limits, and emergency-stop mechanisms;
- supervise experiments and prevent unauthorized access;
- validate actions in simulation or a controlled test environment first;
- do not use the software for safety-critical, unsupervised, or harmful tasks;
- comply with applicable laws, dataset terms, model licenses, and institutional
  review requirements.

The repository does not provide a hosted inference service, remote robot-control
service, authentication system, analytics, or Microsoft telemetry.

## Privacy

For information about Microsoft's privacy practices, see
[Privacy & Cookies](https://go.microsoft.com/fwlink/?LinkId=521839).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and
[SECURITY.md](SECURITY.md) for vulnerability reporting. Do not report security
vulnerabilities in public GitHub issues.

## Third-party software

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dependencies are installed
separately and remain subject to their respective licenses.

## License

Copyright (c) Microsoft Corporation.

Licensed under the [MIT License](LICENSE). Portions derived from third-party
projects remain subject to their applicable licenses; see
[NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
